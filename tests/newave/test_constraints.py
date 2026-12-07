"""Unit tests for the VminOP, electric, and AGRINT generic constraints converters."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pytest
from inewave.libs.restricoes import Restricoes

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.electrical_translate import Translation
from novomodelo_bridge.core.errors import (
    FieldParseError,
    SourceFileError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)
from novomodelo_bridge.core.generic_constraint_builder import (
    GENERIC_BOUNDS_SCHEMA,
    ConstraintIdAllocator,
    GenericConstraintResult,
    soft_slack,
)
from novomodelo_bridge.core.generic_constraint_format import GENERIC_BOUNDS_COLUMNS
from novomodelo_bridge.core.libs_index import UNREAD_LINES_CODE
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.constraints import (
    ElectricConstraintResult,
    _cascade_sum,
    _curve_seasonalizes,
    _ElectricConstraintSkip,
    _ElectricExpression,
    _ElectricTermSkip,
    _entity_tables,
    _formula_expression,
    _Formulas,
    _is_stored_energy_reservoir,
    _parse_re_dat,
    _translate_formulas,
    _vminop_pct_by_stage,
    _warn_if_non_fixa_penalization,
    compute_accumulated_integrated_productivities,
    compute_accumulated_productivities,
    convert_agrint_constraints,
    convert_electric_constraints,
    convert_flow_constraints,
    convert_vminop_constraints,
    translate_flow_formulas,
)
from novomodelo_bridge.newave.converters.network import (
    DEFAULT_MICRO_PENALTIES,
    convert_penalties,
    rhq_slack_cost,
)
from novomodelo_bridge.newave.converters.pumping import PumpingInputs
from novomodelo_bridge.newave.horizon import StudyHorizon, study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from novomodelo_bridge.novomodelo.scalar_parameters import build_scalar_parameters
from tests.conftest import make_case, make_nw_files, write_flag, write_rhq_overlay
from tests.newave.conftest import _make_deficit_df, assert_no_repo_internal_leaks


def _make_cadastro() -> pd.DataFrame:
    """Three-plant cascade: 1 -> 2 -> 3 (3 is the sink).

    Plant 3 has downstream=None (sea).  All have tipo_regulacao="D" and
    simple linear volume_cota polynomials for deterministic productivity.
    """
    data = {
        "nome_usina": ["PLANT_A", "PLANT_B", "PLANT_C"],
        "produtibilidade_especifica": [0.01, 0.02, 0.03],
        "volume_minimo": [100.0, 200.0, 300.0],
        "volume_maximo": [1000.0, 2000.0, 3000.0],
        "volume_referencia": [500.0, 1000.0, 1500.0],
        "canal_fuga_medio": [200.0, 300.0, 400.0],
        "tipo_perda": [0, 0, 0],
        "perdas": [0.0, 0.0, 0.0],
        "tipo_regulacao": ["D", "D", "D"],
        "a0_volume_cota": [300.0, 400.0, 500.0],
        "a1_volume_cota": [0.1, 0.05, 0.02],
        "a2_volume_cota": [0.0, 0.0, 0.0],
        "a3_volume_cota": [0.0, 0.0, 0.0],
        "a4_volume_cota": [0.0, 0.0, 0.0],
    }
    return pd.DataFrame(data, index=pd.Index([1, 2, 3], name="codigo_usina"))


def _make_confhd_df() -> pd.DataFrame:
    """Confhd with 3 plants: 1->2, 2->3, 3->None, all REE=1."""
    return pd.DataFrame(
        {
            "codigo_usina": [1, 2, 3],
            "nome_usina": ["PLANT_A", "PLANT_B", "PLANT_C"],
            "usina_existente": ["EX", "EX", "EX"],
            "codigo_usina_jusante": [2, 3, 0],
            "ree": [1, 1, 1],
            "posto": [1, 2, 3],
            "volume_inicial_percentual": [50.0, 50.0, 50.0],
            "usina_modificada": [0, 0, 0],
        }
    )


class TestStoredEnergyReservoirFilter:
    """VminOP includes only the source model's EARM plant set: monthly-regulating
    reservoirs with usable storage (matching pmo.dat's
    ``produtibilidade_acumulada_calculo_earm``)."""

    @staticmethod
    def _cad(tipo: str, vmin: float, vmax: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "tipo_regulacao": [tipo],
                "volume_minimo": [vmin],
                "volume_maximo": [vmax],
            },
            index=pd.Index([42], name="codigo_usina"),
        )

    def test_monthly_reservoir_with_useful_volume_included(self) -> None:
        assert _is_stored_energy_reservoir(self._cad("M", 100.0, 200.0), 42) is True

    def test_run_of_river_excluded_even_with_useful_volume(self) -> None:
        # JIRAU is 'D' with a large operative volume range but is run-of-river.
        assert _is_stored_energy_reservoir(self._cad("D", 1249.8, 2746.7), 42) is False

    def test_special_regime_excluded_even_with_useful_volume(self) -> None:
        # ITAIPU is 'S' with ~1709 hm3 of useful volume yet not in EARM.
        assert (
            _is_stored_energy_reservoir(self._cad("S", 27695.2, 29403.9), 42) is False
        )

    def test_monthly_without_useful_volume_excluded(self) -> None:
        assert _is_stored_energy_reservoir(self._cad("M", 100.0, 100.0), 42) is False

    def test_unknown_code_excluded(self) -> None:
        assert _is_stored_energy_reservoir(self._cad("M", 100.0, 200.0), 999) is False


class TestNonFixaPenalizationWarning:
    """curva.dat TIPO DE PENALIZACAO = 0 (FIXA) matches novomodelo-bridge's VminOP
    modelling and needs no warning; any other penalization (1 = MAXPEN) is not
    reproduced, so the conversion warns that a VminOP-penalty difference is
    expected."""

    def test_fixa_does_not_warn(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.WARNING):
            fired = _warn_if_non_fixa_penalization([0, 11, 1])
        assert fired is False
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_fixa_logs_info_confirmation(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.INFO):
            _warn_if_non_fixa_penalization([0, 11, 1])
        assert "FIXA" in caplog.text
        assert "matches" in caplog.text

    def test_non_fixa_emits_warning(self, caplog) -> None:
        import logging

        with caplog.at_level(logging.WARNING):
            fired = _warn_if_non_fixa_penalization([1, 11, 1])
        assert fired is True
        assert "MAXPEN" in caplog.text

    def test_none_does_not_warn(self) -> None:
        assert _warn_if_non_fixa_penalization(None) is False

    def test_empty_does_not_warn(self) -> None:
        assert _warn_if_non_fixa_penalization([]) is False

    def test_malformed_first_field_does_not_warn(self) -> None:
        assert _warn_if_non_fixa_penalization(["x"]) is False

    def test_non_fixa_emits_structured_warning_diagnostic(self) -> None:
        with dx.collect() as collected:
            fired = _warn_if_non_fixa_penalization([1, 11, 1])

        assert fired is True
        assert len(collected) == 1
        diag = collected[0]
        assert diag.code == "vminop-penalization-not-fixa"
        assert diag.severity is Severity.WARNING
        assert diag.category == "Special constraints"
        assert diag.title == "Security curve penalized as FIXA, not MAXPEN"
        assert "TIPO DE PENALIZACAO = 1 (MAXPEN)" in diag.summary
        assert diag.remediation is None

    def test_fixa_emits_structured_info_diagnostic(self) -> None:
        with dx.collect() as collected:
            fired = _warn_if_non_fixa_penalization([0, 11, 1])

        assert fired is False
        assert len(collected) == 1
        diag = collected[0]
        assert diag.code == "vminop-penalization-fixa"
        assert diag.severity is Severity.INFO
        assert diag.category == "Special constraints"
        assert "FIXA" in diag.summary
        assert "matches" in diag.summary

    def test_non_fixa_no_sink_fallback_logs_one_warning(self, caplog) -> None:
        """With no active collect() sink, emit() degrades to a single logging
        record."""
        import logging

        with caplog.at_level(logging.WARNING):
            _warn_if_non_fixa_penalization([1, 11, 1])

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "MAXPEN" in warnings[0].message


class TestCurveSeasonalizes:
    """curva.dat's third penalization field selects post-study seasonalization
    of the security curve; absence/garbage defaults to freeze (manual p.32-33)."""

    def test_flag_set_seasonalizes(self) -> None:
        assert _curve_seasonalizes([0, 11, 1]) is True

    def test_flag_clear_freezes(self) -> None:
        assert _curve_seasonalizes([0, 11, 0]) is False

    def test_missing_third_field_freezes(self) -> None:
        assert _curve_seasonalizes([0, 11]) is False

    def test_none_values_freeze(self) -> None:
        assert _curve_seasonalizes([None, None, None]) is False

    def test_none_and_empty_freeze(self) -> None:
        assert _curve_seasonalizes(None) is False
        assert _curve_seasonalizes([]) is False


class TestAccumulatedProductivity:
    def test_sink_plant_has_own_productivity_only(self) -> None:
        cadastro = _make_cadastro()
        confhd_df = _make_confhd_df()
        acc = compute_accumulated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )

        # Plant 3 is the sink (downstream=None).
        # Its own productivity: 0.03 * (500 + 0.02*1500 - 400) = 0.03 * 130 = 3.9
        own_3 = 0.03 * ((500.0 + 0.02 * 1500.0) - 400.0)
        assert acc[3] == pytest.approx(own_3)

    def test_middle_plant_accumulates_downstream(self) -> None:
        cadastro = _make_cadastro()
        confhd_df = _make_confhd_df()
        acc = compute_accumulated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )

        own_3 = 0.03 * ((500.0 + 0.02 * 1500.0) - 400.0)
        own_2 = 0.02 * ((400.0 + 0.05 * 1000.0) - 300.0)
        assert acc[2] == pytest.approx(own_2 + own_3)

    def test_upstream_plant_accumulates_full_chain(self) -> None:
        cadastro = _make_cadastro()
        confhd_df = _make_confhd_df()
        acc = compute_accumulated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )

        own_3 = 0.03 * ((500.0 + 0.02 * 1500.0) - 400.0)
        own_2 = 0.02 * ((400.0 + 0.05 * 1000.0) - 300.0)
        own_1 = 0.01 * ((300.0 + 0.1 * 500.0) - 200.0)
        assert acc[1] == pytest.approx(own_1 + own_2 + own_3)

    def test_independent_plants_no_accumulation(self) -> None:
        """Two plants with no cascade link each have only own productivity."""
        cadastro = _make_cadastro()
        confhd_df = _make_confhd_df().copy()
        # Break the cascade: all plants have downstream=0
        confhd_df["codigo_usina_jusante"] = [0, 0, 0]

        acc = compute_accumulated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )

        own_1 = 0.01 * ((300.0 + 0.1 * 500.0) - 200.0)
        own_2 = 0.02 * ((400.0 + 0.05 * 1000.0) - 300.0)
        own_3 = 0.03 * ((500.0 + 0.02 * 1500.0) - 400.0)
        assert acc[1] == pytest.approx(own_1)
        assert acc[2] == pytest.approx(own_2)
        assert acc[3] == pytest.approx(own_3)


class TestAccumulatedIntegratedProductivities:
    """Cascade sum of integrated ρ — what VminOP uses for the rho_acum_h{id}
    override and the per-stage RHS."""

    def test_cascade_uses_integral_for_monthly_reservoir(self) -> None:
        # Monthly-regulating ('M') reservoirs use the volmin→volmax integral (the source
        # model's produtibilidade_equivalente_volmin_volmax), NOT h at
        # volume_referencia.
        cadastro = _make_cadastro()
        cadastro["tipo_regulacao"] = "M"
        confhd_df = _make_confhd_df()
        acc = compute_accumulated_integrated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )
        # PLANT_A: 0.01 · (300 + 0.1·550 − 200) = 0.01 · 155 = 1.55
        # PLANT_B: 0.02 · (400 + 0.05·(200+2000)/2 − 300) = 0.02 · 155 = 3.1
        # PLANT_C: 0.03 · (500 + 0.02·(300+3000)/2 − 400) = 0.03 · 133 = 3.99
        own_a = 0.01 * (300.0 + 0.1 * 550.0 - 200.0)
        own_b = 0.02 * (400.0 + 0.05 * (200.0 + 2000.0) / 2.0 - 300.0)
        own_c = 0.03 * (500.0 + 0.02 * (300.0 + 3000.0) / 2.0 - 400.0)
        assert acc[3] == pytest.approx(own_c)
        assert acc[2] == pytest.approx(own_b + own_c)
        assert acc[1] == pytest.approx(own_a + own_b + own_c)

    def test_cascade_uses_point_at_vref_for_run_of_river(self) -> None:
        # Run-of-river ('D') plants use the point productivity at volume_referencia,
        # matching the source model's EARM convention for them.
        cadastro = _make_cadastro()  # all tipo_regulacao == "D"
        confhd_df = _make_confhd_df()
        acc = compute_accumulated_integrated_productivities(
            cadastro, confhd_df, fictitious=frozenset()
        )
        # PLANT_A @vref=500: 0.01 · (300 + 0.1·500 − 200) = 0.01 · 150 = 1.5
        # PLANT_B @vref=1000: 0.02 · (400 + 0.05·1000 − 300) = 0.02 · 150 = 3.0
        # PLANT_C @vref=1500: 0.03 · (500 + 0.02·1500 − 400) = 0.03 · 130 = 3.9
        own_a = 0.01 * (300.0 + 0.1 * 500.0 - 200.0)
        own_b = 0.02 * (400.0 + 0.05 * 1000.0 - 300.0)
        own_c = 0.03 * (500.0 + 0.02 * 1500.0 - 400.0)
        assert acc[3] == pytest.approx(own_c)
        assert acc[2] == pytest.approx(own_b + own_c)
        assert acc[1] == pytest.approx(own_a + own_b + own_c)


class TestBuildScalarParameters:
    """build_scalar_parameters declares the per-hydro computed family for every
    hydro, then the caller's per_stage and expression entries."""

    def test_declares_the_computed_family_per_hydro(self) -> None:
        d = build_scalar_parameters([1, 0, 1])
        entries = d["scalar_parameters"]
        assert [e["name"] for e in entries] == [
            "rho_eq_h0",
            "rho_acum_h0",
            "rho_eq_mwh_h0",
            "rho_acum_mwh_h0",
            "earm_max_mwh_h0",
            "min_storage_h0",
            "max_storage_h0",
            "rho_eq_h1",
            "rho_acum_h1",
            "rho_eq_mwh_h1",
            "rho_acum_mwh_h1",
            "earm_max_mwh_h1",
            "min_storage_h1",
            "max_storage_h1",
        ]
        assert all(e["kind"] == "computed" for e in entries)
        assert [e["computed_spec"]["tag"] for e in entries[:7]] == [
            "equivalent_productivity",
            "accumulated_productivity",
            "integrated_equivalent_productivity_mwh_per_hm3",
            "integrated_accumulated_productivity_mwh_per_hm3",
            "max_stored_energy_mwh",
            "min_storage",
            "max_storage",
        ]
        assert {e["computed_spec"]["hydro_id"] for e in entries[7:]} == {1}

    def test_per_stage_entries_follow_the_computed_family(self) -> None:
        d = build_scalar_parameters([0], per_stage={"pct_vminop_ree1": [0.2, 0.25]})
        entries = d["scalar_parameters"]
        assert entries[-1] == {
            "id": 7,
            "name": "pct_vminop_ree1",
            "kind": "per_stage",
            "values": [[0, 0.2], [1, 0.25]],
        }

    def test_expression_entries_follow_the_per_stage_entries(self) -> None:
        d = build_scalar_parameters(
            [0],
            per_stage={"p": [1.0]},
            expressions={"rho_chain_mwh_h0": "@rho_eq_mwh_h0 + @p"},
        )
        entries = d["scalar_parameters"]
        assert [e["kind"] for e in entries[-2:]] == ["per_stage", "expression"]
        assert entries[-1] == {
            "id": 8,
            "name": "rho_chain_mwh_h0",
            "kind": "expression",
            "expression": "@rho_eq_mwh_h0 + @p",
        }

    def test_ids_are_contiguous_from_zero(self) -> None:
        d = build_scalar_parameters(
            [0, 1], per_stage={"p": [1.0]}, expressions={"e": "2.0 * @p"}
        )
        ids = [e["id"] for e in d["scalar_parameters"]]
        assert ids == list(range(len(ids)))


class TestConvertVminopConstraints:
    def test_returns_none_when_curva_absent(self, tmp_path) -> None:
        case = make_case(tmp_path, curva=None)
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[], thermal_codes=[])
        assert convert_vminop_constraints(case, id_map) is None

    def test_returns_none_when_curva_aversao_zero(self, tmp_path) -> None:
        """dger.dat curva_aversao=0 means the source model disabled the risk-aversion
        curve; novomodelo-bridge must skip VminOP constraints even when curva.dat is present
        on disk."""
        mock_dger = MagicMock()
        mock_dger.curva_aversao = 0
        # curva.dat is present (non-None reader), but curva_aversao=0 disables it.
        case = make_case(
            make_nw_files(tmp_path, curva=tmp_path / "curva.dat"),
            curva=MagicMock(),
            dger=mock_dger,
        )
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[], thermal_codes=[])

        assert convert_vminop_constraints(case, id_map) is None


def _make_vminop_no_hydro_case(tmp_path: Path) -> tuple[NewaveCase, NewaveIdMap]:
    """A VminOP case where REE 1 has a curva.dat entry but zero hydro plants."""
    from datetime import datetime as _dt

    dger = MagicMock()
    dger.mes_inicio_estudo = 1
    dger.ano_inicio_estudo = 2020
    dger.num_anos_estudo = 1
    dger.num_anos_pos_estudo = 0
    dger.curva_aversao = 1

    curva = MagicMock()
    curva.curva_seguranca = pd.DataFrame(
        {"codigo_ree": [1], "data": [_dt(2020, 1, 1)], "valor": [50.0]}
    )
    curva.configuracoes_penalizacao = [0, 11, 1]
    curva.custos_penalidades = None

    confhd = MagicMock()
    confhd.usinas = pd.DataFrame(
        columns=[
            "codigo_usina",
            "nome_usina",
            "usina_existente",
            "codigo_usina_jusante",
            "ree",
            "posto",
            "volume_inicial_percentual",
            "usina_modificada",
        ]
    )

    hidr = MagicMock()
    hidr.cadastro = pd.DataFrame()

    ree = MagicMock()
    ree.rees = pd.DataFrame({"codigo": [1], "nome": ["SUDESTE"]})

    case = make_case(
        tmp_path, dger=dger, curva=curva, confhd=confhd, hidr=hidr, ree=ree
    )
    id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[], thermal_codes=[])
    return case, id_map


class TestConvertVminopConstraintsEmission:
    """Emission-shape coverage for the two loop-accumulated VminOP diagnostics."""

    def test_ree_with_no_hydro_plants_emits_not_expressible(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_vminop_no_hydro_case(tmp_path)

        with dx.collect() as collected:
            result = convert_vminop_constraints(case, id_map)

        assert result is None  # no constraint survives -> builder.result() is None
        by_code = {d.code: d for d in collected}
        assert set(by_code) == {
            "vminop-penalization-fixa",
            "vminop-ree-not-expressible",
        }
        diag = by_code["vminop-ree-not-expressible"]
        assert diag.severity is Severity.INFO
        assert diag.category == "Special constraints"
        assert diag.table is not None
        assert diag.table.columns == ["Code", "Name", "Reason"]
        assert len(diag.table.rows) == 1
        assert diag.table.rows[0][0] == 1
        assert diag.table.rows[0][1] == "SUDESTE"

        assert_no_repo_internal_leaks(collected)

    def test_nonpositive_penalty_emits_clamp_diagnostic(self, tmp_path: Path) -> None:
        from datetime import datetime as _dt

        cadastro = _make_cadastro()
        cadastro["tipo_regulacao"] = "M"  # stored-energy reservoirs (EARM set)
        confhd_df = _make_confhd_df()

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0
        dger.curva_aversao = 1

        curva = MagicMock()
        curva.curva_seguranca = pd.DataFrame(
            {"codigo_ree": [1], "data": [_dt(2020, 1, 1)], "valor": [50.0]}
        )
        curva.configuracoes_penalizacao = [0, 11, 1]
        curva.custos_penalidades = pd.DataFrame(
            {"codigo_ree": [1], "penalidade": [-5.0]}
        )

        confhd = MagicMock()
        confhd.usinas = confhd_df

        hidr = MagicMock()
        hidr.cadastro = cadastro

        ree = MagicMock()
        ree.rees = pd.DataFrame({"codigo": [1], "nome": ["SUDESTE"]})

        case = make_case(
            tmp_path, dger=dger, curva=curva, confhd=confhd, hidr=hidr, ree=ree
        )
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[1, 2, 3], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_vminop_constraints(case, id_map)

        assert result is not None
        by_code = {d.code: d for d in collected}
        assert "vminop-penalty-nonpositive" in by_code
        diag = by_code["vminop-penalty-nonpositive"]
        assert diag.severity is Severity.WARNING
        assert diag.category == "Special constraints"
        assert diag.table is not None
        assert diag.table.columns == [
            "Code",
            "Name",
            "Declared penalty",
            "Applied penalty",
        ]
        assert diag.table.rows == [[1, "SUDESTE", -5.0, 1000.0]]

        assert_no_repo_internal_leaks(collected)


# ---------------------------------------------------------------------------
# restricao-eletrica.csv formula translation
# ---------------------------------------------------------------------------

_CSV = Path("restricao-eletrica.csv")


class TestElectricFormula:
    """A restricao-eletrica.csv formula translated onto the case's entities."""

    # Ids follow the sorted codes: hydros 66 -> 0, 204 -> 1, ..., 287 -> 5;
    # thermal 7 -> 0; subsystems 1 -> 0, 2 -> 1, ..., 11 -> 4. Plant 300 is a
    # confhd.dat plant that generates nothing, left out of the id map.
    _ID_MAP = NewaveIdMap(
        subsystem_ids=[1, 2, 3, 4, 11],
        hydro_codes=[66, 204, 261, 284, 285, 287],
        thermal_codes=[7],
    )
    _LINES = {(1, 2): 0, (1, 3): 1, (1, 4): 2, (1, 11): 3, (3, 11): 4, (4, 11): 5}
    _IDLE = frozenset({300})

    def _formulas(self, formula: str, **others: str) -> _Formulas:
        """The file's formulas translated: *formula* as constraint 1's, and
        *others* (``c2=...``) as the other constraints'."""
        formulas = {1: formula} | {
            int(name.removeprefix("c")): text for name, text in others.items()
        }
        tables = _entity_tables(self._ID_MAP, self._LINES, self._IDLE)
        return _translate_formulas(formulas, tables, _CSV)

    def _translate(
        self, formula: str, **others: str
    ) -> tuple[_ElectricExpression | _ElectricConstraintSkip, list[_ElectricTermSkip]]:
        """Constraint 1's expression or skip, and the terms it left out."""
        translations = self._formulas(formula, **others).translations
        skips: list[_ElectricTermSkip] = []
        return _formula_expression(1, translations[1], skips), skips

    def _text(self, formula: str, **others: str) -> str:
        expression, skips = self._translate(formula, **others)
        assert isinstance(expression, _ElectricExpression)
        assert skips == []
        return expression.text

    @pytest.mark.parametrize(
        ("formula", "text"),
        [
            (
                "ger_usih(285) + ger_usih(287)",
                "hydro_generation(4) + hydro_generation(5)",
            ),
            ("0.5ger_usih(66)", "0.5 * hydro_generation(0)"),
            ("2 ger_usih(66)", "2 * hydro_generation(0)"),
            ("ger_usit(7)", "thermal_generation(0)"),
            (
                "1.0ener_interc(2,1) + 0.5ger_usih(66)",
                "1.0 * line_flow(source_bus=1, target_bus=0) "
                "+ 0.5 * hydro_generation(0)",
            ),
            (
                "2(ger_usih(66) - ger_usih(204))",
                "2 * (hydro_generation(0) - hydro_generation(1))",
            ),
            ("ger_usih(66) * 2", "hydro_generation(0) * 2"),
            ("ger_usih(66) / 4", "hydro_generation(0) / 4"),
        ],
    )
    def test_a_decision_term_becomes_its_case_variable(
        self, formula: str, text: str
    ) -> None:
        assert self._text(formula) == text

    def test_ener_interc_names_the_flow_by_its_direction(self) -> None:
        """The source model's interchange is non-negative and directional,
        so the pair's order picks the flow's source and target buses."""
        assert self._text("ener_interc(1,2)") == "line_flow(source_bus=0, target_bus=1)"
        assert self._text("ener_interc(2,1)") == "line_flow(source_bus=1, target_bus=0)"

    def test_re_reads_another_constraint_as_a_named_expression(self) -> None:
        formulas = self._formulas(
            "re(2) + ger_usih(66)", c2="re(3)", c3="ger_usih(204)", c4="ger_usit(7)"
        )

        assert formulas.translations[1].text == (
            "@restriction_2_formula + hydro_generation(0)"
        )
        assert formulas.expression_records([1]) == [
            {"name": "restriction_2_formula", "expression": "@restriction_3_formula"},
            {"name": "restriction_3_formula", "expression": "hydro_generation(1)"},
        ]
        assert formulas.expression_records([4]) == []

    @pytest.mark.parametrize(
        ("others", "cycle"),
        [
            ({}, "constraint 1 -> constraint 1"),
            (
                {"c2": "ger_usih(66) + re(1)"},
                "constraint 1 -> constraint 2 -> constraint 1",
            ),
        ],
    )
    def test_formulas_that_read_each_other_in_a_cycle_are_refused(
        self, others: dict[str, str], cycle: str
    ) -> None:
        formula = "re(2)" if others else "re(1)"

        with pytest.raises(FieldParseError) as err:
            self._formulas(formula, **others)

        assert str(err.value) == (
            f"restricao-eletrica.csv: electrical expressions form a cycle: {cycle}"
        )
        assert (err.value.path, err.value.field) == (str(_CSV), "RE")

    @pytest.mark.parametrize(
        ("formula", "text", "load_terms"),
        [
            (
                "ger_usih(66) - demanda(1) + 100",
                "hydro_generation(0) - bus_load_value(0) + 100",
                ("demanda(1)",),
            ),
            (
                "ger_usih(66) - val_demanda(2)",
                "hydro_generation(0) - bus_load_value(1)",
                (),
            ),
            (
                "ger_usih(66) - demanda_sin",
                "hydro_generation(0) - (bus_load_value(0) + bus_load_value(1) "
                "+ bus_load_value(2) + bus_load_value(3) + bus_load_value(4))",
                ("demanda_sin",),
            ),
        ],
    )
    def test_a_demand_term_reads_the_bus_load(
        self, formula: str, text: str, load_terms: tuple[str, ...]
    ) -> None:
        """A demand is the case's bus load, all buses' for the system; a bare
        ``demanda`` or ``demanda_sin`` is listed as an LP load term."""
        expression, skips = self._translate(formula)

        assert expression == _ElectricExpression(text, load_terms)
        assert skips == []

    @pytest.mark.parametrize(
        ("formula", "text"),
        [
            (
                "ger_usih(66) + se(demanda(1) > 10, 100, 0)",
                "hydro_generation(0) + if(bus_load_value(0) > 10, 100, 0)",
            ),
            (
                "se(demanda(1) > 10, 2ger_usih(66) + 100, 2ger_usih(66))",
                "if(bus_load_value(0) > 10, 2 * hydro_generation(0) + 100, "
                "2 * hydro_generation(0))",
            ),
        ],
    )
    def test_a_se_becomes_an_if(self, formula: str, text: str) -> None:
        assert self._text(formula) == text

    @pytest.mark.parametrize(
        ("formula", "others"),
        [
            ("se(demanda(1) > 10, ger_usih(66), ger_usih(204))", {}),
            ("se(demanda(1) > 10, ger_usih(66), 0)", {}),
            ("se(demanda(1) > 10, re(2), ger_usih(66))", {"c2": "ger_usih(204)"}),
        ],
    )
    def test_a_se_whose_branches_write_different_lp_terms_is_refused(
        self, formula: str, others: dict[str, str]
    ) -> None:
        with pytest.raises(UnsupportedSourceError) as err:
            self._formulas(formula, **others)

        assert str(err.value).startswith(
            f"restricao-eletrica.csv: constraint 1: electrical expression {formula!r}"
        )
        assert "the branches of the se write different LP terms" in str(err.value)
        assert (err.value.path, err.value.field) == (str(_CSV), "RE")
        diagnostic = diagnostic_from_exception(err.value, context="Conversion")
        assert diagnostic.code == "source-unsupported"

    @pytest.mark.parametrize(
        ("formula", "others", "cited"),
        [
            ("se(ger_usih(66) > 0, 1, 0) + ger_usih(204)", {}, "ger_usih(66)"),
            (
                "se(re(2) > 0, 1, 0) + ger_usih(204)",
                {"c2": "ger_usit(7)"},
                "re(2), which reads ger_usit(7)",
            ),
        ],
    )
    def test_a_condition_that_reads_a_decision_term_is_refused(
        self, formula: str, others: dict[str, str], cited: str
    ) -> None:
        with pytest.raises(FieldParseError) as err:
            self._formulas(formula, **others)

        assert str(err.value) == (
            f"restricao-eletrica.csv: constraint 1: electrical expression {formula!r}: "
            f"{cited}: a condition reads input data only, not a decision variable"
        )
        assert (err.value.path, err.value.field) == (str(_CSV), "RE")
        diagnostic = diagnostic_from_exception(err.value, context="Conversion")
        assert diagnostic.code == "source-field-parse"

    @pytest.mark.parametrize(
        ("formula", "others", "cited", "problem"),
        [
            pytest.param(
                "ger_usih(66) * ger_usih(204)",
                {},
                "ger_usih(66) * ger_usih(204)",
                "a product of two LP terms is not linear",
                id="a-product-of-decision-terms",
            ),
            pytest.param(
                "re(2) * ger_usih(66)",
                {"c2": "ger_usih(204)"},
                "re(2) * ger_usih(66)",
                "a product of two LP terms is not linear",
                id="a-product-through-re",
            ),
            pytest.param(
                "100 / ger_usih(66)",
                {},
                "100 / ger_usih(66)",
                "a division by an expression that reads an LP term is not linear",
                id="a-division-by-a-decision-term",
            ),
            pytest.param(
                "ger_usih(66) / 0",
                {},
                "ger_usih(66) / 0",
                "a division by zero",
                id="a-division-by-zero",
            ),
            pytest.param(
                "1E+308 * 10 * ger_usih(66)",
                {},
                "1E+308 * 10",
                "evaluates to a value that is not finite",
                id="a-value-that-is-not-finite",
            ),
        ],
    )
    def test_a_formula_that_is_not_linear_is_refused(
        self, formula: str, others: dict[str, str], cited: str, problem: str
    ) -> None:
        with pytest.raises(FieldParseError) as err:
            self._formulas(formula, **others)

        assert str(err.value) == (
            f"restricao-eletrica.csv: constraint 1: electrical expression {formula!r}: "
            f"{cited}: {problem}"
        )
        assert (err.value.path, err.value.field) == (str(_CSV), "RE")
        diagnostic = diagnostic_from_exception(err.value, context="Conversion")
        assert diagnostic.code == "source-field-parse"

    def test_a_condition_that_reads_a_formula_of_data_converts(self) -> None:
        text = self._text("se(re(2) > 0, 1, 0) + ger_usih(66)", c2="demanda(1) + 100")

        assert text == "if(@restriction_2_formula > 0, 1, 0) + hydro_generation(0)"

    @pytest.mark.parametrize(
        "formula",
        [
            "se(disp_usih(66) > 0, 1, 0) + ger_usih(204)",
            "disp_usih(66) * ger_usih(66)",
        ],
    )
    def test_an_availability_novomodelo_refuses_is_not_converted_first(
        self, formula: str
    ) -> None:
        """The case has no availability term, so the constraint is left out
        before novomodelo's refusal of one in a condition, or as a
        coefficient, applies."""
        expression, skips = self._translate(formula)

        assert isinstance(expression, _ElectricConstraintSkip)
        assert (expression.kind, expression.term) == ("unsupported", "disp_usih(66)")
        assert skips == []

    @pytest.mark.parametrize(
        ("kind", "formula", "code"),
        [
            ("hydro-unmapped", "ger_usih(9999)", 9999),
            ("thermal-unmapped", "ger_usit(8)", 8),
        ],
    )
    def test_a_plant_absent_from_the_deck_leaves_the_constraint_out(
        self, kind: str, formula: str, code: int
    ) -> None:
        expression, skips = self._translate(f"ger_usih(66) + {formula}")

        assert expression == _ElectricConstraintSkip(1, "outside")
        assert [(s.constraint_code, s.kind, s.plant_code, s.source) for s in skips] == [
            (1, kind, code, "restricao-eletrica.csv")
        ]

    def test_a_pair_without_interchange_is_zero_in_the_sum(self) -> None:
        expression, skips = self._translate("ger_usih(66) + ener_interc(2,3)")

        assert expression == _ElectricExpression("hydro_generation(0) + 0")
        assert [(s.kind, s.sys_from, s.sys_to) for s in skips] == [("no-line", 2, 3)]

    def test_a_pair_without_interchange_alone_leaves_no_sum(self) -> None:
        expression, _ = self._translate("ener_interc(2,3)")

        assert expression == _ElectricConstraintSkip(1, "termless")

    def test_a_formula_of_data_only_leaves_no_sum(self) -> None:
        expression, _ = self._translate("demanda(1) + 100")

        assert expression == _ElectricConstraintSkip(1, "termless")

    def test_a_plant_that_generates_nothing_is_zero_in_the_sum(self) -> None:
        expression, skips = self._translate("ger_usih(66) + 2ger_usih(300)")

        assert expression == _ElectricExpression("hydro_generation(0) + 2 * 0")
        assert [(s.constraint_code, s.kind, s.plant_code, s.source) for s in skips] == [
            (1, "hydro-idle", 300, "restricao-eletrica.csv")
        ]

    def test_a_constraint_left_out_reports_only_the_term_that_left_it_out(
        self,
    ) -> None:
        expression, skips = self._translate(
            "ger_usih(300) + ener_interc(2,3) + ger_usih(9999)"
        )

        assert expression == _ElectricConstraintSkip(1, "outside")
        assert [(s.kind, s.plant_code) for s in skips] == [("hydro-unmapped", 9999)]

    def test_a_term_read_through_re_counts_for_the_reading_constraint(self) -> None:
        expression, skips = self._translate("re(2) + ger_usih(66)", c2="ger_usih(9999)")

        assert expression == _ElectricConstraintSkip(1, "outside")
        assert [(s.constraint_code, s.kind, s.plant_code) for s in skips] == [
            (1, "hydro-unmapped", 9999)
        ]

    @pytest.mark.parametrize(
        ("formula", "reason"),
        [
            ("ener_comerc(1)", "commercial energy"),
            ("ger_pee(3)", "renewable parks"),
            ("ger_conjh(66, 1)", "unit-group generation"),
            ("disp_usih(66)", "available-power"),
            ("carga_ande", "ANDE load"),
            ("peq_PCH_NE", "small-plant series"),
            ("demanda(9)", "subsystem sistema.dat does not declare"),
            ("ener_interc(9, 1)", "subsystem sistema.dat does not declare"),
        ],
    )
    def test_a_term_the_case_cannot_carry_leaves_the_constraint_out(
        self, formula: str, reason: str
    ) -> None:
        """The term is reported even beside a code absent from the deck."""
        expression, skips = self._translate(f"ger_usih(9999) + {formula}")

        assert isinstance(expression, _ElectricConstraintSkip)
        assert (expression.kind, expression.term) == ("unsupported", formula)
        assert expression.reason is not None and reason in expression.reason
        assert skips == []

    @pytest.mark.parametrize(
        ("formula", "problem"),
        [
            ("ener_interc(1)", "ener_interc(1): wrong number of arguments"),
            ("ger_usih(66, 2)", "ger_usih(66, 2): wrong number of arguments"),
            (
                "ger_usih(66) + ener_comerc(1, 2)",
                "ener_comerc(1, 2): wrong number of arguments",
            ),
            ("carga_ande(1)", "data term carga_ande takes no arguments"),
            ("ger_usih(66", "'(' is never closed"),
            ("ger_usina(66)", "unknown function 'ger_usina'"),
            ("ger_usih(66) + FLUXO", "unknown name 'FLUXO'"),
            ("re(9)", "constraint 9 has no formula in the file"),
            ("2 *", "expected an operand but the text ends"),
            ("ger_usih(1) )", "')' has no matching '('"),
        ],
    )
    def test_a_malformed_formula_is_refused(self, formula: str, problem: str) -> None:
        """A block argument is malformed too: the source model's terms take
        none."""
        with pytest.raises(FieldParseError) as err:
            self._formulas(formula)

        assert str(err.value).startswith(
            f"restricao-eletrica.csv: constraint 1: electrical expression {formula!r}"
        )
        assert problem in str(err.value)
        assert (err.value.path, err.value.field) == (str(_CSV), "RE")


# ---------------------------------------------------------------------------
# convert_electric_constraints integration tests
# ---------------------------------------------------------------------------


_TWO_SIDED_RE = (
    "RE;1;1.0ger_usih(10)\n"
    "RE-HORIZ-PER;1;2020/01;2020/12\n"
    "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n"
)


def _make_electric_re_case(
    tmp_path: Path,
    re_text: str = _TWO_SIDED_RE,
    *,
    patamar: MagicMock | None = None,
    re_dat: MagicMock | None = None,
    ree: MagicMock | None = None,
    idle: frozenset[int] = frozenset(),
) -> tuple[NewaveCase, NewaveIdMap]:
    """Return a ``(case, id_map)`` pair whose ``restricao-eletrica.csv`` is
    *re_text*, by default a two-sided ``[50, 200]`` limit on ``ger_usih(10)``
    over 2020, with ``dger``/``sistema`` mocked to a 1-year 2020 study carrying
    no exchange data and a one-tier deficit curve. *patamar*, *re_dat* and *ree* replace the
    one-block patamar.dat, the absent re.dat and the REE-less ree.dat; *idle*
    are the confhd.dat plants the case leaves out as generating nothing.
    """
    re_path = tmp_path / "restricao-eletrica.csv"
    re_path.write_text(re_text, encoding="latin-1")

    dger = MagicMock()
    dger.mes_inicio_estudo = 1
    dger.ano_inicio_estudo = 2020
    dger.num_anos_estudo = 1
    dger.num_anos_pos_estudo = 0

    sistema = MagicMock()
    sistema.limites_intercambio = None
    sistema.custo_deficit = _make_deficit_df(n_patamares=1)
    sistema.numero_patamares_deficit = 1

    parsed: dict[str, object] = {
        "dger": dger,
        "sistema": sistema,
        "re_dat": re_dat,
        "idle_hydro_codes": idle,
    }
    if patamar is not None:
        parsed["patamar"] = patamar
    if ree is not None:
        parsed["ree"] = ree
    files = make_nw_files(
        tmp_path,
        restricao_eletrica=re_path,
        re_dat=None if re_dat is None else tmp_path / "re.dat",
    )
    case = make_case(files, **parsed)
    id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])
    return case, id_map


class TestConvertElectricConstraints:
    def test_switched_off_csv_is_ignored_and_reported(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(tmp_path)
        case.dger.restricoes_eletricas_especiais = 0

        with dx.collect() as collected:
            assert convert_electric_constraints(case, id_map) is None

        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "restricao-eletrica.csv" in collected[0].title

    def test_switched_off_re_dat_is_ignored_and_reported(self, tmp_path: Path) -> None:
        """With ``RESTRICOES ELETRICAS = 0`` a present re.dat is never parsed."""
        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0
        dger.restricoes_eletricas = 0
        case = make_case(make_nw_files(tmp_path, re_dat=tmp_path / "re.dat"), dger=dger)
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            assert convert_electric_constraints(case, id_map) is None

        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "re.dat" in collected[0].title

    def test_returns_none_when_the_deck_declares_no_csv(self, tmp_path: Path) -> None:
        case = make_case(tmp_path, re_dat=None)
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[], thermal_codes=[])
        assert convert_electric_constraints(case, id_map) is None

    def test_two_sided_bound_yields_two_single_sided_f3_constraints(
        self, tmp_path: Path
    ) -> None:
        """A constraint code with both a lower and upper limit produces two
        sense-free constraint objects sharing one expression/name (the reader's
        ``lim_inf``/``lim_sup`` are independent declarations, not one band —
        unlike the DECOMP ``_GenericBuilder``, which does collapse a genuine
        band into one id). Each keeps today's row semantics: one endpoint
        populated, the other null."""
        case, id_map = _make_electric_re_case(tmp_path)

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        constraints, bounds, expressions = result
        assert expressions == []
        assert len(constraints) == 2
        for c in constraints:
            assert set(c) == {"id", "name", "description", "expression", "slack"}
            assert c["name"] == "RE_1"

        rows = bounds.to_pylist()
        by_cid: dict[int, list[dict]] = {}
        for row in rows:
            by_cid.setdefault(row["constraint_id"], []).append(row)
        assert len(by_cid) == 2

        lower_rows = [
            r for rs in by_cid.values() for r in rs if r["bound_lower"] is not None
        ]
        upper_rows = [
            r for rs in by_cid.values() for r in rs if r["bound_upper"] is not None
        ]
        # Every row is single-sided: the opposite endpoint is null.
        assert all(r["bound_upper"] is None for r in lower_rows)
        assert all(r["bound_lower"] is None for r in upper_rows)
        assert {r["bound_lower"] for r in lower_rows} == {50.0}
        assert {r["bound_upper"] for r in upper_rows} == {200.0}
        # The two ids partition the rows: the lower-only id never carries an
        # upper-only row and vice versa.
        lower_ids = {r["constraint_id"] for r in lower_rows}
        upper_ids = {r["constraint_id"] for r in upper_rows}
        assert lower_ids != upper_ids
        assert lower_ids | upper_ids == set(by_cid)

    def test_bounds_schema_matches_canonical_generic_bounds_schema(
        self, tmp_path: Path
    ) -> None:
        """NEWAVE's emitted bounds table has the canonical
        ``GENERIC_BOUNDS_SCHEMA`` (``constraint_id``/``stage_id`` non-nullable),
        the schema DECOMP emits too: both tracks route through the same
        ``GenericConstraintBuilder``."""
        case, id_map = _make_electric_re_case(tmp_path)

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert result.bounds.schema.equals(GENERIC_BOUNDS_SCHEMA)

    @pytest.mark.parametrize(
        ("limits", "lower", "upper"),
        [
            ("1;;200.", set(), {200.0}),
            ("1;50.;", {50.0}, set()),
            ("1;50.", {50.0}, set()),
            ("1;-1.1e30;200.", set(), {200.0}),
        ],
        ids=["blank-lower", "blank-upper", "missing-upper", "lower-sentinel"],
    )
    def test_a_blank_or_sentinel_limit_is_unbounded(
        self, tmp_path: Path, limits: str, lower: set[float], upper: set[float]
    ) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            f"RE;1;1.0ger_usih(10)\nRE-LIM-FORM-PER-PAT;1;2020/01;2020/12;{limits}\n",
        )

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert len(result.constraints) == 1
        rows = result.bounds.to_pylist()
        assert {r["bound_lower"] for r in rows if r["bound_lower"] is not None} == lower
        assert {r["bound_upper"] for r in rows if r["bound_upper"] is not None} == upper

    def test_a_conditional_limit_is_not_converted(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;"
            "se(demanda(1) < 1000, 10000, 8500);200.\n",
        )

        with pytest.raises(UnsupportedSourceError, match="is not converted yet") as err:
            convert_electric_constraints(case, id_map)
        assert "se(demanda(1) < 1000, 10000, 8500)" in str(err.value)
        assert err.value.field == "RE-LIM-FORM-PER-PAT"
        diagnostic = diagnostic_from_exception(err.value, context="Conversion")
        assert diagnostic.code == "source-unsupported"

    def test_a_limit_neither_a_number_nor_an_expression_is_refused(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\nRE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;1.2.3\n",
        )

        with pytest.raises(
            FieldParseError, match="neither a number nor an electrical expression"
        ) as err:
            convert_electric_constraints(case, id_map)
        assert "'1.2.3'" in str(err.value)
        assert err.value.field == "RE-LIM-FORM-PER-PAT"

    def test_a_period_that_is_not_a_date_is_rejected(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            _TWO_SIDED_RE.replace("RE-HORIZ-PER;1;2020/01", "RE-HORIZ-PER;1;1"),
        )

        with pytest.raises(
            SourceFileError, match=r"RE-HORIZ-PER line without a readable start period"
        ):
            convert_electric_constraints(case, id_map)

    def test_lines_the_reader_keeps_as_text_are_warned(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            _TWO_SIDED_RE
            + "re;2;1.0ger_usih(10)\nRESTRICAO-ELETRICA-FORMULA;3;ger_usih(10)\n",
        )

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["name"] for c in result.constraints} == {"RE_1"}
        [unread] = [d for d in collected if d.code == UNREAD_LINES_CODE]
        assert unread.table is not None
        assert unread.table.rows == [
            ["re;2;1.0ger_usih(10)"],
            ["RESTRICAO-ELETRICA-FORMULA;3;ger_usih(10)"],
        ]

    def test_the_electric_fallback_is_ten_times_the_maximum_declared_deficit_cost(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_electric_re_case(tmp_path)
        priced_past_the_count = pd.DataFrame(
            [
                {
                    "codigo_submercado": 1,
                    "nome_submercado": "SE",
                    "ficticio": 0,
                    "patamar_deficit": 3,
                    "custo": 9999.0,
                    "corte": None,
                }
            ]
        )
        case.sistema.custo_deficit = pd.concat(
            [_make_deficit_df(n_patamares=2), priced_past_the_count],
            ignore_index=True,
        )
        case.sistema.numero_patamares_deficit = 2

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert result.constraints
        for c in result.constraints:
            assert c["slack"] == {
                "enabled": True,
                "penalty": 10000.0,
                "penalty_basis": "per_hour",
            }

    def test_a_refused_deficit_curve_stops_the_electric_conversion(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_electric_re_case(tmp_path)
        case.sistema.custo_deficit = _make_deficit_df(n_patamares=2)
        case.sistema.numero_patamares_deficit = 0

        with pytest.raises(FieldParseError) as refused:
            convert_electric_constraints(case, id_map)

        assert refused.value.field == "NUMERO DE PATAMARES DE DEFICIT"


def _valid_ree_reader(*, end_month: int = 12, end_year: int = 2020):
    """A REE.DAT reader with a clean individualizado cutoff (no diagnostic)."""
    ree = MagicMock()
    ree.rees = pd.DataFrame(
        {
            "codigo": [1],
            "nome": ["SUDESTE"],
            "mes_fim_individualizado": [end_month],
            "ano_fim_individualizado": [end_year],
        }
    )
    return ree


class TestConvertElectricConstraintsEmission:
    """Emission-shape coverage for convert_electric_constraints' diagnostics."""

    @staticmethod
    def _two_source_case(
        tmp_path: Path, idle: frozenset[int]
    ) -> tuple[NewaveCase, NewaveIdMap]:
        """Constraint 1, a formula on plants 10 and 9999, and constraint 2, an
        RE.DAT set of plants 10 and 9998, in a case holding only plant 10."""
        re_dat_reader = MagicMock()
        re_dat_reader.usinas_conjuntos = pd.DataFrame(
            {"conjunto": [2, 2], "codigo_usina": [10, 9998]}
        )
        re_dat_reader.restricoes = pd.DataFrame(
            {
                "conjunto": [2],
                "mes_inicio": [1],
                "ano_inicio": [2020],
                "mes_fim": [12],
                "ano_fim": [2020],
                "patamar": [0],
                "restricao": [500.0],
            }
        )
        return _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10) + 1.0ger_usih(9999)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            re_dat=re_dat_reader,
            ree=_valid_ree_reader(),
            idle=idle,
        )

    def test_hydro_unmapped_from_formula_and_re_dat_sources(
        self, tmp_path: Path
    ) -> None:
        """A hydro term on a plant confhd.dat does not declare leaves its
        constraint out, whether a formula or an RE.DAT set names the plant;
        both land in one warning, with the Source column telling them apart."""
        case, id_map = self._two_source_case(tmp_path, frozenset())

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is None
        by_code = {d.code: d for d in collected}
        diag = by_code["electric-constraint-hydro-unmapped"]
        assert diag.severity is Severity.WARNING
        assert diag.category == "Special constraints"
        assert diag.table is not None
        assert diag.table.columns == ["Constraint", "Plant code", "Source"]
        rows = {(r[0], r[1], r[2]) for r in diag.table.rows}
        assert rows == {(1, 9999, "restricao-eletrica.csv"), (2, 9998, "re.dat")}
        assert "electric-constraint-skipped" not in by_code

        assert_no_repo_internal_leaks(collected)

    def test_idle_plant_from_formula_and_re_dat_sources(self, tmp_path: Path) -> None:
        """A term on a plant that generates nothing is left out of its sum and
        the rest of the constraint is kept, whichever source names the plant."""
        case, id_map = self._two_source_case(tmp_path, frozenset({9998, 9999}))

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {(c["name"], c["expression"]) for c in result.constraints} == {
            ("RE_1", "1.0 * hydro_generation(0) + 1.0 * 0"),
            ("RE_2", "hydro_generation(0)"),
        }
        by_code = {d.code: d for d in collected}
        diag = by_code["electric-constraint-term-idle-plant"]
        assert diag.severity is Severity.INFO
        assert diag.table is not None
        assert diag.table.columns == ["Constraint", "Plant code", "Source"]
        rows = {(r[0], r[1], r[2]) for r in diag.table.rows}
        assert rows == {(1, 9999, "restricao-eletrica.csv"), (2, 9998, "re.dat")}
        assert "electric-constraint-hydro-unmapped" not in by_code

        assert_no_repo_internal_leaks(collected)

    def test_interchange_no_line_is_zero_in_the_sum(self, tmp_path: Path) -> None:
        case, _ = _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10) + 1.0ener_interc(2,3)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            ree=_valid_ree_reader(),
        )
        id_map = NewaveIdMap(subsystem_ids=[2, 3], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["expression"] for c in result.constraints} == {
            "1.0 * hydro_generation(0) + 1.0 * 0"
        }
        by_code = {d.code: d for d in collected}
        diag = by_code["electric-constraint-interchange-no-line"]
        assert diag.table is not None
        assert diag.table.columns == ["Constraint", "From", "To"]
        assert diag.table.rows == [[1, 2, 3]]
        assert diag.severity is Severity.INFO
        assert diag.remediation is None

        assert_no_repo_internal_leaks(collected)

    def test_malformed_formula_is_refused(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10) + 1.0ener_interc(2)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
        )

        with pytest.raises(FieldParseError) as err:
            convert_electric_constraints(case, id_map)

        assert str(err.value) == (
            "restricao-eletrica.csv: constraint 1: electrical expression "
            "'1.0ger_usih(10) + 1.0ener_interc(2)': ener_interc(2): wrong number "
            "of arguments; expected ener_interc(from, to)"
        )
        assert err.value.path == str(tmp_path / "restricao-eletrica.csv")
        assert err.value.field == "RE"

    def test_unsupported_term_leaves_its_constraint_out(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) + ener_comerc(1)\n"
            "RE;2;ger_usih(10)\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n"
            "RE-LIM-FORM-PER-PAT;2;2020/01;2020/12;1;50.;200.\n",
        )

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["name"] for c in result.constraints} == {"RE_2"}
        by_code = {d.code: d for d in collected}
        diag = by_code["electric-constraint-term-unsupported"]
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [1, "ener_comerc(1)", "the case has no commercial energy variable"]
        ]
        assert "electric-constraint-skipped" not in by_code

        assert_no_repo_internal_leaks(collected)

    def test_a_demand_term_reads_the_bus_load_and_the_limits_stay_raw(
        self, tmp_path: Path
    ) -> None:
        """``ger_usih(10) - demanda(1) + 100`` in ``[50, 200]`` keeps the
        demand and the constant in the expression, which shift both limits in
        novomodelo as the source model shifts them, so the rows hold the limits
        as the file declares them."""
        case, _ = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) - demanda(1) + 100\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["expression"] for c in result.constraints} == {
            "hydro_generation(0) - bus_load_value(0) + 100"
        }
        rows = result.bounds.to_pylist()
        assert sorted(
            (r["stage_id"], r["bound_lower"])
            for r in rows
            if r["bound_lower"] is not None
        ) == [(stage, 50.0) for stage in range(12)]
        assert sorted(
            (r["stage_id"], r["bound_upper"])
            for r in rows
            if r["bound_upper"] is not None
        ) == [(stage, 200.0) for stage in range(12)]

    def test_bare_demand_terms_of_kept_constraints_are_listed(
        self, tmp_path: Path
    ) -> None:
        """``demanda`` and ``demanda_sin`` count in the source model's CMO and
        are listed; ``val_demanda`` and a left-out constraint's terms are not."""
        case, _ = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) - demanda(1) + demanda_sin\n"
            "RE;2;ger_usih(10) - val_demanda(1)\n"
            "RE;3;ger_usih(10) + ener_comerc(1) - demanda(1)\n"
            + "".join(
                f"RE-LIM-FORM-PER-PAT;{cod};2020/01;2020/12;1;50.;200.\n"
                for cod in (1, 2, 3)
            ),
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["name"] for c in result.constraints} == {"RE_1", "RE_2"}
        [diag] = [d for d in collected if d.code == "electric-constraint-demand-in-cmo"]
        assert diag.severity is Severity.WARNING
        assert diag.title == "Electric constraint demand terms left out of the CMO (2)"
        assert diag.table is not None
        assert diag.table.rows == [[1, "demanda(1)"], [1, "demanda_sin"]]
        assert diag.remediation is not None
        assert "restricao-eletrica.csv" in diag.remediation

    _DEMAND_ON_THREE_BLOCKS = (
        "RE;1;ger_usih(10) - demanda(1) + 100\n"
        "RE-HORIZ-PER;1;2020/01;2020/12\n"
        + "".join(
            f"RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;{p};50.;200.\n" for p in (1, 2, 3)
        )
    )

    def test_a_demand_term_keeps_the_raw_limit_on_each_block(
        self, tmp_path: Path
    ) -> None:
        case, _ = _make_electric_re_case(
            tmp_path,
            self._DEMAND_ON_THREE_BLOCKS,
            patamar=MagicMock(numero_patamares=3),
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        rows = result.bounds.to_pylist()
        cells = [(s, b) for s in range(12) for b in range(3)]
        assert sorted(
            (r["stage_id"], r["block_id"], r["bound_upper"])
            for r in rows
            if r["bound_upper"] is not None
        ) == [(s, b, 200.0) for s, b in cells]
        assert sorted(
            (r["stage_id"], r["block_id"], r["bound_lower"])
            for r in rows
            if r["bound_lower"] is not None
        ) == [(s, b, 50.0) for s, b in cells]

    def test_a_demand_term_keeps_the_raw_re_dat_ceiling_after_the_cutoff(
        self, tmp_path: Path
    ) -> None:
        """Constraint 1's re.dat ceiling of 500 replaces the csv's 200 on
        stage 11, the first after the individualized period, as declared."""
        re_dat_reader = MagicMock()
        re_dat_reader.usinas_conjuntos = pd.DataFrame(
            {"conjunto": [1], "codigo_usina": [10]}
        )
        re_dat_reader.restricoes = pd.DataFrame(
            {
                "conjunto": [1],
                "mes_inicio": [1],
                "ano_inicio": [2020],
                "mes_fim": [12],
                "ano_fim": [2020],
                "patamar": [0],
                "restricao": [500.0],
            }
        )
        case, _ = _make_electric_re_case(
            tmp_path,
            self._DEMAND_ON_THREE_BLOCKS,
            patamar=MagicMock(numero_patamares=3),
            re_dat=re_dat_reader,
            ree=_valid_ree_reader(),
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert {c["expression"] for c in result.constraints} == {
            "hydro_generation(0) - bus_load_value(0) + 100"
        }
        assert sorted(
            (r["stage_id"], r["block_id"], r["bound_upper"])
            for r in result.bounds.to_pylist()
            if r["bound_upper"] is not None
        ) == [(s, b, 500.0 if s == 11 else 200.0) for s in range(12) for b in range(3)]

    def test_re_writes_the_formula_it_reads_as_an_expression(
        self, tmp_path: Path
    ) -> None:
        """Constraint 1 reads constraint 2's formula as a named expression,
        written once beside the constraints; constraint 3 reads constraint 4's
        but is left out, so constraint 4's formula is not written for it."""
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) + re(2)\n"
            "RE;2;2ger_usih(10)\n"
            "RE;3;re(4) + ger_usih(9999)\n"
            "RE;4;3ger_usih(10)\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;;200.\n"
            "RE-LIM-FORM-PER-PAT;2;2020/01;2020/12;1;;300.\n"
            "RE-LIM-FORM-PER-PAT;3;2020/01;2020/12;1;;400.\n",
        )

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        assert [(c["name"], c["expression"]) for c in result.constraints] == [
            ("RE_1", "hydro_generation(0) + @restriction_2_formula"),
            ("RE_2", "2 * hydro_generation(0)"),
        ]
        assert result.expressions == [
            {"name": "restriction_2_formula", "expression": "2 * hydro_generation(0)"}
        ]

    def test_an_interchange_on_an_undeclared_subsystem_leaves_the_constraint_out(
        self, tmp_path: Path
    ) -> None:
        case, _ = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) + ener_interc(1, 9)\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is None
        diag = {d.code: d for d in collected}["electric-constraint-term-unsupported"]
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [1, "ener_interc(1, 9)", "names a subsystem sistema.dat does not declare"]
        ]

    def test_thermal_absent_from_the_deck_leaves_the_constraint_out(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;ger_usih(10) + ger_usit(5)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
        )

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is None
        diag = {d.code: d for d in collected}["electric-constraint-thermal-unmapped"]
        assert diag.severity is Severity.WARNING
        assert diag.title == (
            "Electric constraints on thermals outside the case not converted (1)"
        )
        assert diag.table is not None
        assert diag.table.rows == [[1, 5, "restricao-eletrica.csv"]]

        assert_no_repo_internal_leaks(collected)

    def test_constraint_skipped_no_valid_terms_and_no_bound_data(
        self, tmp_path: Path
    ) -> None:
        """Two constraint codes hit the two ``electric-constraint-skipped``
        reasons: code 1 has only a term on a plant that generates nothing
        (no valid terms);
        code 2 has a valid expression but a horizon carrying no bound rows."""
        re_path = tmp_path / "restricao-eletrica.csv"
        re_path.write_text(
            "RE;1;1.0ger_usih(9999)\n"
            "RE;2;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-HORIZ-PER;2;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            encoding="latin-1",
        )

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0

        sistema = MagicMock()
        sistema.limites_intercambio = None
        sistema.custo_deficit = _make_deficit_df(n_patamares=1)
        sistema.numero_patamares_deficit = 1

        case = make_case(
            make_nw_files(tmp_path, restricao_eletrica=re_path),
            dger=dger,
            sistema=sistema,
            re_dat=None,
            ree=_valid_ree_reader(),
            idle_hydro_codes=frozenset({9999}),
        )
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is None  # both codes dropped -> no surviving constraint
        by_code = {d.code: d for d in collected}
        termless = by_code["electric-constraint-skipped"]
        assert termless.severity is Severity.WARNING
        assert termless.table is not None
        assert termless.table.rows == [[1]]
        unbounded = by_code["electric-constraint-unbounded"]
        assert unbounded.severity is Severity.INFO
        assert unbounded.table is not None
        assert unbounded.table.rows == [[2]]

        assert_no_repo_internal_leaks(collected)

    def test_electric_penalty_falls_back_to_the_hard_tier(self, tmp_path: Path) -> None:
        case, id_map = _make_electric_re_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;;200.\n",
            ree=_valid_ree_reader(),
        )
        case.sistema.custo_deficit = _make_deficit_df(n_patamares=2)
        case.sistema.numero_patamares_deficit = 2

        result = convert_electric_constraints(case, id_map)

        assert result is not None
        [constraint] = result.constraints
        assert constraint["slack"] == soft_slack(10000.0, "per_hour")

    def test_electric_penalty_unreadable_records_exception_text(
        self, tmp_path: Path
    ) -> None:
        class _BadPenalid:
            @property
            def penalidades(self) -> pd.DataFrame:
                raise ValueError("corrupt PENALID.DAT")

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0

        sistema = MagicMock()
        sistema.limites_intercambio = None
        sistema.custo_deficit = _make_deficit_df(n_patamares=1)
        sistema.numero_patamares_deficit = 1

        re_path = tmp_path / "restricao-eletrica.csv"
        files = make_nw_files(
            tmp_path, penalid=tmp_path / "penalid.dat", restricao_eletrica=re_path
        )
        re_path.write_text(
            "RE;1;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            encoding="latin-1",
        )

        case = make_case(
            files,
            dger=dger,
            sistema=sistema,
            re_dat=None,
            penalid=_BadPenalid(),
            ree=_valid_ree_reader(),
            idle_hydro_codes=frozenset(),
        )
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        by_code = {d.code: d for d in collected}
        diag = by_code["electric-penalty-unreadable"]
        assert diag.severity is Severity.WARNING
        assert diag.table is None
        assert diag.notes == ["Reason: ValueError: corrupt PENALID.DAT"]

        assert_no_repo_internal_leaks(collected)

    def test_re_dat_unreadable_records_diagnostic(self, tmp_path: Path) -> None:
        re_path = tmp_path / "restricao-eletrica.csv"
        re_path.write_text(
            "RE;1;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            encoding="latin-1",
        )

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0

        sistema = MagicMock()
        sistema.limites_intercambio = None
        sistema.custo_deficit = _make_deficit_df(n_patamares=1)
        sistema.numero_patamares_deficit = 1

        files = make_nw_files(
            tmp_path, re_dat=tmp_path / "RE.DAT", restricao_eletrica=re_path
        )
        case = NewaveCase(files=files)
        case.__dict__["dger"] = dger
        case.__dict__["sistema"] = sistema
        case.__dict__["ree"] = _valid_ree_reader()
        case.__dict__["idle_hydro_codes"] = frozenset()
        case.__dict__["hidr"] = MagicMock(cadastro=pd.DataFrame())
        # ``case.re_dat`` is a cached_property; deleting the pre-seeded slot and
        # patching the class descriptor to raise reproduces a genuine read
        # failure without touching disk.
        with patch.object(
            NewaveCase, "re_dat", property(lambda self: (_ for _ in ()).throw(OSError))
        ):
            id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

            with dx.collect() as collected:
                result = convert_electric_constraints(case, id_map)

        assert result is not None
        by_code = {d.code: d for d in collected}
        diag = by_code["re-dat-unreadable"]
        assert diag.severity is Severity.WARNING
        assert "none of its generation limits" in diag.summary

        assert_no_repo_internal_leaks(collected)

    def test_individualizado_cutoff_unknown_no_entries(self, tmp_path: Path) -> None:
        re_path = tmp_path / "restricao-eletrica.csv"
        re_path.write_text(
            "RE;1;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2020/01;2020/12\n"
            "RE-LIM-FORM-PER-PAT;1;2020/01;2020/12;1;50.;200.\n",
            encoding="latin-1",
        )

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1
        dger.num_anos_pos_estudo = 0

        sistema = MagicMock()
        sistema.limites_intercambio = None
        sistema.custo_deficit = _make_deficit_df(n_patamares=1)
        sistema.numero_patamares_deficit = 1

        empty_ree = MagicMock()
        empty_ree.rees = pd.DataFrame()

        case = make_case(
            make_nw_files(tmp_path, restricao_eletrica=re_path),
            dger=dger,
            sistema=sistema,
            re_dat=None,
            ree=empty_ree,
            idle_hydro_codes=frozenset(),
        )
        id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        by_code = {d.code: d for d in collected}
        diag = by_code["individualizado-cutoff-unknown"]
        assert diag.severity is Severity.WARNING
        assert diag.table is None

        assert_no_repo_internal_leaks(collected)

    def test_individualizado_cutoff_blank_records_reason(self, tmp_path: Path) -> None:
        blank_ree = MagicMock()
        blank_ree.rees = pd.DataFrame(
            {
                "codigo": [1],
                "nome": ["SUDESTE"],
                "submercado": [1],
                "mes_fim_individualizado": [float("nan")],
                "ano_fim_individualizado": [float("nan")],
            }
        )
        case, id_map = _make_electric_re_case(tmp_path, ree=blank_ree)

        with dx.collect() as collected:
            result = convert_electric_constraints(case, id_map)

        assert result is not None
        diag = {d.code: d for d in collected}["individualizado-cutoff-unknown"]
        assert diag.severity is Severity.WARNING
        assert "could not be read from ree.dat" in diag.summary
        assert diag.notes == ["Reason: ValueError: cannot convert float NaN to integer"]

        assert_no_repo_internal_leaks(collected)


# ---------------------------------------------------------------------------
# convert_agrint_constraints tests
# ---------------------------------------------------------------------------


def _make_minimal_case(
    tmp_path: Path,
    *,
    agrint: Path | None = None,
    dger: object | None = None,
):
    """Return a ``NewaveCase`` with minimal inputs for AGRINT tests.

    ``patamar`` points to a missing path so ``case.patamar`` reads it via the
    real ``Patamar.read`` and yields ``numero_patamares=None`` (→ 1 patamar).
    A parsed ``dger`` reader can
    be pre-injected so ``case.dger`` returns it without touching disk.
    """
    files = make_nw_files(tmp_path, agrint=agrint)
    parsed: dict[str, object] = {}
    if dger is not None:
        parsed["dger"] = dger
    return make_case(files, **parsed)


_AGRINT_CONTENT = """\
AGRUPAMENTOS DE INTERCAMBIO
 # AG A   B   COEF
 XXX XXX XXX XX.XXXX
   1   1   3  1.0000
   2   3   1  1.0000
 999
LIMITES POR GRUPO
  # AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3
 XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.
   1   1 2020  2 2020  10000.  10000.  10000.
   2   1 2020  1 2020   5000.   5000.   5000.
 999
"""


def _make_dger_mock_for_agrint():
    """Dger mock for study starting Jan 2020, 1 year."""
    dger = MagicMock()
    dger.mes_inicio_estudo = 1
    dger.ano_inicio_estudo = 2020
    dger.num_anos_estudo = 1
    dger.num_anos_pos_estudo = 0
    return dger


class TestConvertAgrintConstraints:
    def test_returns_none_when_agrint_absent(self, tmp_path: Path) -> None:
        """Returns None when agrint path is None."""
        case = _make_minimal_case(tmp_path, agrint=None)
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])
        assert convert_agrint_constraints(case, id_map) is None

    def test_switched_off_agrint_is_ignored_and_reported(self, tmp_path: Path) -> None:
        """``AGRUPAMENTO LIVRE = 0`` leaves a present agrint.dat out, as the
        source model does, with one INFO diagnostic naming the switch."""
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        dger = _make_dger_mock_for_agrint()
        dger.agrupamento_livre = 0
        case = _make_minimal_case(tmp_path, agrint=agrint_path, dger=dger)
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with dx.collect() as collected:
            assert convert_agrint_constraints(case, id_map) is None

        assert [d.code for d in collected] == ["dger-switch-off"]
        assert collected[0].severity is Severity.INFO
        assert "agrint.dat" in collected[0].title

    def test_produces_constraints_from_agrint_dat(self, tmp_path: Path) -> None:
        """Parses a minimal AGRINT file and produces one constraint per group."""
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        # Line map: canonical (1,3) -> line_id=0
        fake_line_map = {(1, 3): 0}

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value=fake_line_map,
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        constraints, bounds_table = result
        assert len(constraints) == 2

    def test_constraint_has_no_sense_key(self, tmp_path: Path) -> None:
        """AGRINT constraint objects have exactly novomodelo's sense-free keys."""
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        for c in result[0]:
            assert set(c) == {"id", "name", "description", "expression", "slack"}
            assert c["slack"]["enabled"] is False

    def test_allocator_offset_applied(self, tmp_path: Path) -> None:
        """A non-default allocator's starting id is added to all constraint IDs."""
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            result_0 = convert_agrint_constraints(case, id_map)
            result_5 = convert_agrint_constraints(
                case, id_map, allocator=ConstraintIdAllocator(5)
            )

        assert result_0 is not None and result_5 is not None
        ids_0 = [c["id"] for c in result_0[0]]
        ids_5 = [c["id"] for c in result_5[0]]
        assert ids_5 == [i + 5 for i in ids_0]

    def test_bounds_table_schema(self, tmp_path: Path) -> None:
        """Bounds table has the interval schema (bound_lower/bound_upper, no bound)."""
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        _, bounds_table = result
        assert isinstance(bounds_table, pa.Table)
        assert set(bounds_table.schema.names) == set(GENERIC_BOUNDS_COLUMNS)

    def test_post_study_freezes_at_last_study_value(self, tmp_path: Path) -> None:
        """Post-study AGRINT limits freeze at the last study stage value and ignore
        future-dated agrint.dat entries (the source model convention — the pmo.dat
        "LIMITES DOS AGRUPAMENTOS DE INTERCAMBIO" POS row is flat at the last study
        December value)."""
        content = (
            "AGRUPAMENTOS DE INTERCAMBIO\n"
            " #AG A   B   COEF\n"
            " XXX XXX XXX XX.XXXX\n"
            "   1   1   3  1.0000\n"
            " 999\n"
            "LIMITES POR GRUPO\n"
            "  #AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3\n"
            " XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.\n"
            "   1   1 2020 12 2020  10000.  10000.  10000.\n"
            "   1   1 2021 12 2021  20000.  20000.  20000.\n"
            " 999\n"
        )
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(content, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        dger = MagicMock()
        dger.mes_inicio_estudo = 1
        dger.ano_inicio_estudo = 2020
        dger.num_anos_estudo = 1  # study_months = 12 (Jan–Dec 2020)
        dger.num_anos_pos_estudo = 1  # post-study 2021 → stages 12–23

        case = _make_minimal_case(tmp_path, agrint=agrint_path, dger=dger)
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        _, bounds = result
        # Every AGRINT constraint is a `<=` ceiling, so its value lives in
        # `bound_upper`; `bound_lower` is always null.
        b0 = (
            bounds.to_pandas()
            .query("block_id == 0")
            .set_index("stage_id")["bound_upper"]
        )
        # Study (0–11): 10000.
        assert b0[0] == 10000.0
        assert b0[11] == 10000.0
        # Post-study (12–23): frozen at 10000, NOT the 2021 entry's 20000.
        for s in range(12, 24):
            assert b0[s] == 10000.0

    def test_multi_term_group_with_mixed_directions(self, tmp_path: Path) -> None:
        """Mixed direction terms (typical of NOFICT1 hubs) each pick the right
        variable.

        This pins the source model Group 4 case (``Interc(11→1) + Interc(11→3) ≤ 8000``)
        — both terms target a fictitious bus from subsystems with smaller codes, so
        canonically the lines are (1,11) and (3,11) but the directional flow we care
        about is the reverse one on each. The converter must emit
        ``line_reverse(line_1_11) + line_reverse(line_3_11)``, not signed
        ``-line_exchange`` terms, otherwise the constraint silently allows extra flow
        when one of the lines runs in its canonical (direct) direction.
        """
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(
            "AGRUPAMENTOS DE INTERCAMBIO\n"
            " #AG A   B   COEF\n"
            " XXX XXX XXX XX.XXXX\n"
            "   4  11   1  1.0000\n"
            "   4  11   3  1.0000\n"
            " 999\n"
            "LIMITES POR GRUPO\n"
            "  #AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3\n"
            " XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.\n"
            "   4   1 2020 12 2020   8000.   8000.   8000.\n"
            " 999\n",
            encoding="latin-1",
        )
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3, 11], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 11): 3, (3, 11): 4},
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        constraints, _ = result
        assert len(constraints) == 1
        expr = constraints[0]["expression"]
        # Both terms are reverse direction on their canonical lines.
        assert "line_reverse(3)" in expr
        assert "line_reverse(4)" in expr
        # No signed line_exchange anywhere in the output.
        assert "line_exchange" not in expr
        # Coefficient stays positive — direction is encoded by variable.
        assert not expr.lstrip().startswith("-")

    def test_reversed_direction_uses_line_reverse(self, tmp_path: Path) -> None:
        """Flow A->B where A>B emits ``line_reverse``; canonical uses ``line_direct``.

        The source model's ``Interc(A→B)`` is a non-negative directional flow, so the
        converter picks ``line_direct`` (canonical A<B) or ``line_reverse`` (reversed
        A>B) instead of a signed ``line_exchange`` with a negated coefficient.  This
        keeps the constraint tight at fictitious hubs where one flow can be in its
        non-canonical direction.
        """
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            result = convert_agrint_constraints(case, id_map)

        assert result is not None
        # Group 1: flow(1->3), canonical (1,3) => line_direct, no leading '-'.
        c1 = result[0][0]
        assert c1["expression"].startswith("line_direct(0)")
        assert "line_exchange" not in c1["expression"]

        # Group 2: flow(3->1), reverse of canonical => line_reverse with a
        # positive coefficient (no leading '-').
        c2 = result[0][1]
        assert c2["expression"].startswith("line_reverse(0)")
        assert "line_exchange" not in c2["expression"]
        assert not c2["expression"].startswith("-")


def _three_block_agrint_case(tmp_path: Path, limit_line: str) -> NewaveCase:
    """A 3-block, one-year case whose single AGRINT group 1 (1 -> 3) has one
    limit record, *limit_line*; sistema.dat lists the pair so the group has a line."""
    agrint_path = tmp_path / "agrint.dat"
    agrint_path.write_text(
        "AGRUPAMENTOS DE INTERCAMBIO\n"
        " #AG A   B   COEF\n"
        " XXX XXX XXX XX.XXXX\n"
        "   1   1   3  1.0000\n"
        " 999\n"
        "LIMITES POR GRUPO\n"
        "  #AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3\n"
        " XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.\n"
        f"{limit_line}\n"
        " 999\n",
        encoding="latin-1",
    )
    sistema = MagicMock()
    sistema.limites_intercambio = pd.DataFrame(
        [
            {
                "submercado_de": 1,
                "submercado_para": 3,
                "flag": 0,
                "sentido": 0,
                "data": datetime(2020, 1, 1),
                "valor": 1000.0,
            }
        ]
    )
    return make_case(
        make_nw_files(tmp_path, agrint=agrint_path),
        dger=_make_dger_mock_for_agrint(),
        patamar=MagicMock(numero_patamares=3),
        sistema=sistema,
    )


def test_an_agrint_term_lands_on_its_line_when_another_pair_appears_later(
    tmp_path: Path,
) -> None:
    """Pair 1-2 first appears in February; it sorts before pair 1-99, so the
    first month's pairs alone would number 1-99 as line 0, which is 1-2's."""
    from novomodelo_bridge.newave.converters.network import convert_lines
    from tests.newave.conftest import _make_sistema_mock

    jan, feb = datetime(2023, 1, 1), datetime(2023, 2, 1)
    limits = [
        (1, 99, jan),
        (99, 1, jan),
        (1, 99, feb),
        (99, 1, feb),
        (1, 2, feb),
        (2, 1, feb),
    ]
    sistema = _make_sistema_mock()
    sistema.limites_intercambio = pd.DataFrame(
        [
            {
                "submercado_de": de,
                "submercado_para": para,
                "flag": 0,
                "sentido": 0,
                "data": data,
                "valor": 1000.0,
            }
            for de, para, data in limits
        ]
    )
    dger = _make_dger_mock_for_agrint()
    dger.ano_inicio_estudo = 2023
    agrint_path = tmp_path / "agrint.dat"
    agrint_path.write_text(
        "AGRUPAMENTOS DE INTERCAMBIO\n"
        " # AG A   B   COEF\n"
        " XXX XXX XXX XX.XXXX\n"
        "   1   1  99  1.0000\n"
        " 999\n"
        "LIMITES POR GRUPO\n"
        "  # AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3\n"
        " XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.\n"
        "   1   1 2023 12 2023   5000.   5000.   5000.\n"
        " 999\n",
        encoding="latin-1",
    )
    case = make_case(
        make_nw_files(tmp_path, agrint=agrint_path), dger=dger, sistema=sistema
    )
    id_map = NewaveIdMap(subsystem_ids=[1, 2, 99], hydro_codes=[], thermal_codes=[])

    lines = convert_lines(case, id_map, micro_penalties=DEFAULT_MICRO_PENALTIES)[
        "lines"
    ]
    line_1_99 = next(
        line["id"]
        for line in lines
        if (line["source_bus_id"], line["target_bus_id"])
        == (id_map.bus_id(1), id_map.bus_id(99))
    )
    result = convert_agrint_constraints(case, id_map)

    assert result is not None
    assert [c["expression"] for c in result[0]] == [f"line_direct({line_1_99})"]


class TestAgrintBlankLimitColumns:
    def test_blank_block_repeats_the_previous_block_limit(self, tmp_path: Path) -> None:
        case = _three_block_agrint_case(
            tmp_path, "   1   1 2020 12 2020  10000.   9000."
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        result = convert_agrint_constraints(case, id_map)

        assert result is not None
        bounds = result.bounds.to_pandas()
        first_stage = bounds[bounds["stage_id"] == 0].sort_values("block_id")
        assert list(first_stage["bound_upper"]) == [10000.0, 9000.0, 9000.0]

    def test_blank_first_block_is_a_parse_error(self, tmp_path: Path) -> None:
        case = _three_block_agrint_case(
            tmp_path, "   1   1 2020 12 2020           9000.   8000."
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with pytest.raises(FieldParseError, match="group 1 has no first block limit"):
            convert_agrint_constraints(case, id_map)


class TestConvertAgrintConstraintsEmission:
    """Emission-shape coverage for convert_agrint_constraints' diagnostics."""

    def test_no_line_and_empty_group_both_recorded(self, tmp_path: Path) -> None:
        """Group 1 has one resolvable term and one unresolvable term (dropped,
        recorded); group 2 has only an unresolvable term (the whole group is
        dropped, recorded separately)."""
        content = (
            "AGRUPAMENTOS DE INTERCAMBIO\n"
            " #AG A   B   COEF\n"
            " XXX XXX XXX XX.XXXX\n"
            "   1   1   3  1.0000\n"
            "   1   2   9  1.0000\n"
            "   2   5   6  1.0000\n"
            " 999\n"
            "LIMITES POR GRUPO\n"
            "  #AG MI ANOI MF ANOF LIM_P1  LIM_P2  LIM_P3\n"
            " XXX  XX XXXX XX XXXX XXXXXX. XXXXXX. XXXXXX.\n"
            "   1   1 2020 12 2020  10000.  10000.  10000.\n"
            "   2   1 2020 12 2020   5000.   5000.   5000.\n"
            " 999\n"
        )
        agrint_path = tmp_path / "agrint.dat"
        agrint_path.write_text(content, encoding="latin-1")
        (tmp_path / "dger.dat").touch()

        case = _make_minimal_case(
            tmp_path, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        id_map = NewaveIdMap(subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[])

        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            with dx.collect() as collected:
                result = convert_agrint_constraints(case, id_map)

        assert result is not None  # group 1 still yields a constraint
        by_code = {d.code: d for d in collected}

        no_line = by_code["agrint-interchange-no-line"]
        assert no_line.severity is Severity.INFO
        assert no_line.category == "Special constraints"
        assert no_line.table is not None
        assert no_line.table.columns == ["Group", "From", "To"]
        # Group 2's only term is also unresolvable, so it is recorded here too
        # (per-term), in addition to the whole-group record below.
        assert no_line.table.rows == [[1, 2, 9], [2, 5, 6]]

        empty_group = by_code["agrint-group-empty"]
        assert empty_group.table is not None
        assert empty_group.table.columns == ["Group"]
        assert empty_group.table.rows == [[2]]

        assert_no_repo_internal_leaks(collected)


class TestNewaveCrossEmitterAllocatorContiguity:
    """Threading one ``ConstraintIdAllocator`` across emitter calls (as the
    pipeline does) keeps ids contiguous, closing the old per-emitter
    ``start_id`` arithmetic's gap-on-skip risk."""

    def test_electric_then_agrint_share_contiguous_ids(self, tmp_path: Path) -> None:
        electric_case, _ = _make_electric_re_case(tmp_path)
        # The line the patched numbering below declares joins two subsystems
        # of the case.
        electric_id_map = NewaveIdMap(
            subsystem_ids=[1, 3], hydro_codes=[10], thermal_codes=[]
        )

        agrint_dir = tmp_path / "agrint_case"
        agrint_dir.mkdir()
        agrint_path = agrint_dir / "agrint.dat"
        agrint_path.write_text(_AGRINT_CONTENT, encoding="latin-1")
        (agrint_dir / "dger.dat").touch()
        agrint_case = _make_minimal_case(
            agrint_dir, agrint=agrint_path, dger=_make_dger_mock_for_agrint()
        )
        agrint_id_map = NewaveIdMap(
            subsystem_ids=[1, 3], hydro_codes=[], thermal_codes=[]
        )

        allocator = ConstraintIdAllocator()
        with patch(
            "novomodelo_bridge.newave.converters.constraints.line_ids",
            return_value={(1, 3): 0},
        ):
            electric_result = convert_electric_constraints(
                electric_case, electric_id_map, allocator=allocator
            )
            agrint_result = convert_agrint_constraints(
                agrint_case, agrint_id_map, allocator=allocator
            )

        assert electric_result is not None and agrint_result is not None
        electric_ids = [c["id"] for c in electric_result.constraints]
        agrint_ids = [c["id"] for c in agrint_result.constraints]
        # The two-sided bound still yields two single-sided ids under the
        # shared allocator (Req 3's byte-preservation is unaffected by Req 5's
        # id-threading change).
        assert len(electric_ids) == 2
        assert min(agrint_ids) == max(electric_ids) + 1

    def test_electric_then_flow_share_contiguous_ids(self, tmp_path: Path) -> None:
        electric_case, _ = _make_electric_re_case(tmp_path)
        electric_id_map = NewaveIdMap(
            subsystem_ids=[1, 3], hydro_codes=[10], thermal_codes=[]
        )
        flow_case = NewaveCase.from_directory(write_rhq_overlay(tmp_path / "flow"))

        allocator = ConstraintIdAllocator()
        with (
            dx.collect(),
            patch(
                "novomodelo_bridge.newave.converters.constraints.line_ids",
                return_value={(1, 3): 0},
            ),
        ):
            electric_result = convert_electric_constraints(
                electric_case, electric_id_map, allocator=allocator
            )
            flow_result = convert_flow_constraints(
                flow_case, flow_case.id_map, allocator=allocator, prod_media_sin=0.9
            )

        assert electric_result is not None and flow_result is not None
        electric_ids = [c["id"] for c in electric_result.constraints]
        assert [c["id"] for c in flow_result.constraints] == [max(electric_ids) + 1]


class TestConstraintResultTypes:
    """The constraint converters return named tuples (named + index access)."""

    def test_vminop_result_named_and_tuple_access(self) -> None:
        from novomodelo_bridge.newave.converters.constraints import VminopResult

        bounds = pa.table({"constraint_id": [0]})
        r = VminopResult({"constraints": [1, 2]}, bounds, [3, 4], {"p": [1.0]})
        assert r.constraints_dict == {"constraints": [1, 2]}
        assert r.bounds is bounds
        assert r.referenced_hydro_ids == [3, 4]
        assert r.per_stage_parameters == {"p": [1.0]}
        assert r[2] == [3, 4]

    def test_generic_constraint_result_named_and_tuple_access(self) -> None:
        from novomodelo_bridge.newave.converters.constraints import (
            GenericConstraintResult,
        )

        bounds = pa.table({"constraint_id": [0]})
        r = GenericConstraintResult([{"id": 0}], bounds)
        assert r.constraints == [{"id": 0}]
        assert r.bounds is bounds
        constraints, b = r  # NamedTuple unpack
        assert constraints == [{"id": 0}]


def _make_vminop_case(
    tmp_path: Path,
    *,
    curve: list[tuple[datetime, float]],
    penalty: float = 1488.0,
    num_anos_pos_estudo: int = 0,
    seasonalize: bool = False,
    curve_ree: int = 1,
) -> tuple[NewaveCase, NewaveIdMap]:
    """REE 1 (SUDESTE) over the three-plant monthly-reservoir cascade, with the
    curve read under *curve_ree*."""
    cadastro = _make_cadastro()
    cadastro["tipo_regulacao"] = "M"

    dger = MagicMock()
    dger.mes_inicio_estudo = 1
    dger.ano_inicio_estudo = 2020
    dger.num_anos_estudo = 1
    dger.num_anos_pos_estudo = num_anos_pos_estudo
    dger.curva_aversao = 1

    curva = MagicMock()
    curva.curva_seguranca = pd.DataFrame(
        {
            "codigo_ree": [curve_ree] * len(curve),
            "data": [d for d, _ in curve],
            "valor": [v for _, v in curve],
        }
    )
    curva.configuracoes_penalizacao = [0, 11, 1 if seasonalize else 0]
    curva.custos_penalidades = pd.DataFrame(
        {"codigo_ree": [1], "penalidade": [penalty]}
    )

    confhd = MagicMock()
    confhd.usinas = _make_confhd_df()
    hidr = MagicMock()
    hidr.cadastro = cadastro
    ree = MagicMock()
    ree.rees = pd.DataFrame({"codigo": [1], "nome": ["SUDESTE"]})

    case = make_case(
        tmp_path, dger=dger, curva=curva, confhd=confhd, hidr=hidr, ree=ree
    )
    id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[1, 2, 3], thermal_codes=[])
    return case, id_map


class TestVminopStoredEnergy:
    """VminOP bounds useful stored energy (MWh) with novomodelo's MWh parameters,
    one constraint per REE whose per_unit slack is a price per MWh."""

    def test_expression_bounds_useful_energy_by_curve_fraction(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_vminop_case(tmp_path, curve=[(datetime(2020, 1, 1), 30.0)])

        result = convert_vminop_constraints(case, id_map)

        assert result is not None
        constraint = result.constraints_dict["constraints"][0]
        assert constraint["expression"] == (
            "@rho_acum_mwh_h0 * hydro_useful_volume_final(0)"
            " + @rho_acum_mwh_h1 * hydro_useful_volume_final(1)"
            " + @rho_acum_mwh_h2 * hydro_useful_volume_final(2)"
            " >= @pct_vminop_ree1 * (@earm_max_mwh_h0 + @earm_max_mwh_h1"
            " + @earm_max_mwh_h2)"
        )
        assert result.referenced_hydro_ids == [0, 1, 2]

    def test_one_constraint_per_ree_bounded_on_every_curve_stage(
        self, tmp_path: Path
    ) -> None:
        case, id_map = _make_vminop_case(
            tmp_path,
            curve=[(datetime(2020, m, 1), 20.0 + m) for m in range(1, 13)],
        )

        result = convert_vminop_constraints(case, id_map)

        assert result is not None
        [constraint] = result.constraints_dict["constraints"]
        assert constraint["name"] == "VminOP_SUDESTE"
        rows = result.bounds.to_pylist()
        assert [(r["constraint_id"], r["stage_id"]) for r in rows] == [
            (constraint["id"], s) for s in range(12)
        ]
        assert all(r["bound_lower"] == 0.0 for r in rows)
        assert all(r["bound_upper"] is None and r["block_id"] is None for r in rows)

    def test_penalty_is_a_per_unit_price_per_mwh(self, tmp_path: Path) -> None:
        case, id_map = _make_vminop_case(
            tmp_path,
            curve=[(datetime(2020, m, 1), 20.0) for m in (1, 2)],
            penalty=1488.0,
        )

        result = convert_vminop_constraints(case, id_map)

        assert result is not None
        [constraint] = result.constraints_dict["constraints"]
        assert constraint["slack"] == {
            "enabled": True,
            "penalty": 1488.0,
            "penalty_basis": "per_unit",
        }

    def test_curve_fraction_parameter_covers_every_stage(self, tmp_path: Path) -> None:
        case, id_map = _make_vminop_case(
            tmp_path,
            curve=[(datetime(2020, 1, 1), 30.0), (datetime(2020, 12, 1), 45.0)],
            num_anos_pos_estudo=1,
        )

        result = convert_vminop_constraints(case, id_map)

        assert result is not None
        values = result.per_stage_parameters["pct_vminop_ree1"]
        assert len(values) == 24
        # Percent becomes a fraction; uncovered in-study months stay 0 (no
        # constraint there); the post-study tail freezes at December.
        assert values[0] == pytest.approx(0.30)
        assert values[1] == 0.0
        assert values[11] == pytest.approx(0.45)
        assert values[12:] == pytest.approx([0.45] * 12)
        stages = [r["stage_id"] for r in result.bounds.to_pylist()]
        assert stages == [0, 11, *range(12, 24)]

    def test_seasonalized_tail_repeats_the_study_year(self, tmp_path: Path) -> None:
        case, id_map = _make_vminop_case(
            tmp_path,
            curve=[(datetime(2020, m, 1), float(m)) for m in range(1, 13)],
            num_anos_pos_estudo=1,
            seasonalize=True,
        )

        result = convert_vminop_constraints(case, id_map)

        assert result is not None
        values = result.per_stage_parameters["pct_vminop_ree1"]
        assert values[12:] == pytest.approx([m / 100.0 for m in range(1, 13)])


class TestVminopUnknownRee:
    """A curve REE that ree.dat does not declare means curva.dat was misread."""

    def test_a_curve_ree_missing_from_ree_dat_stops_the_conversion(
        self, tmp_path: Path
    ) -> None:
        # A curva.dat whose REE lines end in trailing spaces once parsed as a
        # single REE 0 holding year-0001 rows, and the run wrote no VminOP.
        case, id_map = _make_vminop_case(
            tmp_path,
            curve=[(datetime(1, 1, 1), float("nan")), (datetime(2020, 1, 1), 30.0)],
            curve_ree=0,
        )

        with dx.collect() as collected, pytest.raises(FieldParseError) as excinfo:
            convert_vminop_constraints(case, id_map)

        assert "REE 0" in str(excinfo.value)
        assert "ree.dat" in str(excinfo.value)
        assert excinfo.value.path == "curva.dat"
        assert collected == []


def _make_coupled_vminop_case(tmp_path: Path) -> tuple[NewaveCase, NewaveIdMap]:
    """REE 1 (UP -> CUT, terminal) coupled to REE 2 through FICT.UP/FICT.CUT -> DOWN.

    FICT.UP stores less than its twin UP; the downstream REE's bound still
    uses UP's useful volume, since the twin does not operate.
    """
    codes = [1, 2, 3, 4, 5]
    cadastro = pd.DataFrame(
        {
            "nome_usina": ["UP", "CUT", "FICT.UP", "FICT.CUT", "DOWN"],
            "produtibilidade_especifica": [0.01, 0.02, 0.0, 0.0, 0.03],
            "volume_minimo": [100.0, 200.0, 100.0, 200.0, 300.0],
            "volume_maximo": [1000.0, 2000.0, 600.0, 2000.0, 3000.0],
            "volume_referencia": [500.0, 1000.0, 500.0, 1000.0, 1500.0],
            "canal_fuga_medio": [200.0, 300.0, 200.0, 300.0, 400.0],
            "tipo_perda": [0] * 5,
            "perdas": [0.0] * 5,
            "tipo_regulacao": ["M"] * 5,
            "a0_volume_cota": [300.0, 400.0, 300.0, 400.0, 500.0],
            "a1_volume_cota": [0.1, 0.05, 0.1, 0.05, 0.02],
            "a2_volume_cota": [0.0] * 5,
            "a3_volume_cota": [0.0] * 5,
            "a4_volume_cota": [0.0] * 5,
        },
        index=pd.Index(codes, name="codigo_usina"),
    )
    confhd_df = pd.DataFrame(
        {
            "codigo_usina": codes,
            "nome_usina": list(cadastro["nome_usina"]),
            "usina_existente": ["EX"] * 5,
            "codigo_usina_jusante": [2, 0, 4, 5, 0],
            "ree": [1, 1, 2, 2, 2],
            "posto": [1, 2, 1, 2, 5],
            "volume_inicial_percentual": [50.0] * 5,
            "usina_modificada": [0] * 5,
        }
    )

    dger = MagicMock()
    dger.mes_inicio_estudo = 1
    dger.ano_inicio_estudo = 2020
    dger.num_anos_estudo = 1
    dger.num_anos_pos_estudo = 0
    dger.curva_aversao = 1

    curva = MagicMock()
    curva.curva_seguranca = pd.DataFrame(
        {
            "codigo_ree": [1, 2],
            "data": [datetime(2020, 1, 1)] * 2,
            "valor": [30.0, 40.0],
        }
    )
    curva.configuracoes_penalizacao = [0, 11, 0]
    curva.custos_penalidades = pd.DataFrame(
        {"codigo_ree": [1, 2], "penalidade": [1488.0, 1488.0]}
    )

    confhd = MagicMock()
    confhd.usinas = confhd_df
    hidr = MagicMock()
    hidr.cadastro = cadastro
    ree = MagicMock()
    ree.rees = pd.DataFrame({"codigo": [1, 2], "nome": ["SUDESTE", "NORDESTE"]})

    case = make_case(
        tmp_path, dger=dger, curva=curva, confhd=confhd, hidr=hidr, ree=ree
    )
    id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[1, 2, 5], thermal_codes=[])
    return case, id_map


class TestVminopReeCoupling:
    """A reservoir cascade the source model cuts between two REEs (e.g. TRES
    MARIAS -> FICT.TRES MA -> SOBRADINHO) counts whole in the reservoir's own
    REE, as the source model's stored energy does."""

    def _convert(self, tmp_path: Path):
        case, id_map = _make_coupled_vminop_case(tmp_path)
        result = convert_vminop_constraints(case, id_map)
        assert result is not None
        return {c["name"]: c for c in result.constraints_dict["constraints"]}, result

    def test_own_ree_counts_the_whole_cascade_below_the_cut(
        self, tmp_path: Path
    ) -> None:
        by_name, _ = self._convert(tmp_path)

        assert by_name["VminOP_SUDESTE"]["expression"] == (
            "@rho_acum_mwh_h0 * hydro_useful_volume_final(0)"
            " + @rho_acum_mwh_h1 * hydro_useful_volume_final(1)"
            " >= @pct_vminop_ree1 * (@earm_max_mwh_h0 + @earm_max_mwh_h1)"
        )

    def test_downstream_ree_counts_only_its_own_reservoirs(
        self, tmp_path: Path
    ) -> None:
        by_name, result = self._convert(tmp_path)

        assert by_name["VminOP_NORDESTE"]["expression"] == (
            "@rho_acum_mwh_h2 * hydro_useful_volume_final(2)"
            " >= @pct_vminop_ree2 * @earm_max_mwh_h2"
        )
        assert result.referenced_hydro_ids == [0, 1, 2]

    def test_only_the_curve_fraction_is_a_per_stage_parameter(
        self, tmp_path: Path
    ) -> None:
        _, result = self._convert(tmp_path)

        assert set(result.per_stage_parameters) == {
            "pct_vminop_ree1",
            "pct_vminop_ree2",
        }


# ---------------------------------------------------------------------------
# Tests: electric constraint validity windows
# ---------------------------------------------------------------------------

_RE_COLUMNS = (
    "conjunto",
    "mes_inicio",
    "ano_inicio",
    "mes_fim",
    "ano_fim",
    "patamar",
    "restricao",
)


def _re_dat_reader(rows: list[tuple[int, int, int, int, int, int, float]]) -> MagicMock:
    reader = MagicMock()
    reader.usinas_conjuntos = pd.DataFrame({"conjunto": [1], "codigo_usina": [10]})
    reader.restricoes = pd.DataFrame(rows, columns=list(_RE_COLUMNS))
    return reader


def test_re_dat_bound_covers_only_its_declared_window(tmp_path: Path) -> None:
    # A patamar-0 row over 2020 plus a narrower patamar-2 row (March-May),
    # inside a three-year horizon.
    reader = _re_dat_reader(
        [(1, 1, 2020, 12, 2020, 0, 500.0), (1, 3, 2020, 5, 2020, 2, 300.0)]
    )
    files = make_nw_files(tmp_path, re_dat=tmp_path / "RE.DAT")

    _, bounds, _ = _parse_re_dat(make_case(files, re_dat=reader), 2020, 1, 36, 3)
    stage_bounds = bounds[1]

    assert set(stage_bounds) == {(sid, b) for sid in range(12) for b in range(3)}
    assert [stage_bounds[(2, b)] for b in range(3)] == [500.0, 300.0, 500.0]
    assert [stage_bounds[(5, b)] for b in range(3)] == [500.0, 500.0, 500.0]


def test_restricao_eletrica_bounds_stop_at_the_declared_end(tmp_path: Path) -> None:
    # Declared for the first quarter of a three-year horizon whose
    # individualizado period ends in December 2020.
    re_path = tmp_path / "restricao-eletrica.csv"
    re_path.write_text(
        "RE;1;1.0ger_usih(10)\n"
        "RE-HORIZ-PER;1;2020/01;2020/03\n"
        "RE-LIM-FORM-PER-PAT;1;2020/01;2020/03;1;50.;200.\n",
        encoding="latin-1",
    )
    dger = MagicMock(
        mes_inicio_estudo=1,
        ano_inicio_estudo=2020,
        num_anos_estudo=3,
        num_anos_pos_estudo=0,
    )
    sistema = MagicMock(
        limites_intercambio=None,
        custo_deficit=_make_deficit_df(n_patamares=1),
        numero_patamares_deficit=1,
    )
    case = make_case(
        make_nw_files(tmp_path, restricao_eletrica=re_path),
        dger=dger,
        sistema=sistema,
        ree=_valid_ree_reader(),
        idle_hydro_codes=frozenset(),
    )
    id_map = NewaveIdMap(subsystem_ids=[], hydro_codes=[10], thermal_codes=[])

    result = convert_electric_constraints(case, id_map)

    assert result is not None
    df = result[1].to_pandas()
    assert set(df[df["bound_upper"].notna()]["stage_id"]) == {0, 1, 2}
    assert set(df[df["bound_lower"].notna()]["stage_id"]) == {0, 1, 2}


class TestConstraintsOnShortenedHorizon:
    """A deck from January 2024 with three study years (36 stages) and one
    post-study year, whose records are dated by 10 + the stage they fall on, and
    90 on every month of the deck's post-study year. The curve can carry 77 on
    every month of 2028, past the deck's horizon end, and the limit fixtures give
    each month of 2024 to 2028 a value of its own."""

    @staticmethod
    def _horizon(
        study_months: int | None = None, post_study_months: int | None = None
    ) -> StudyHorizon:
        dger = MagicMock(
            mes_inicio_estudo=1,
            ano_inicio_estudo=2024,
            num_anos_estudo=3,
            num_anos_pos_estudo=1,
        )
        return study_horizon(dger, study_months, post_study_months)

    @staticmethod
    def _curve(*, past_deck_end: bool = False) -> pd.DataFrame:
        months = [(2024 + s // 12, s % 12 + 1, 10.0 + s) for s in range(36)]
        months += [(2027, m, 90.0) for m in range(1, 13)]
        if past_deck_end:
            months += [(2028, m, 77.0) for m in range(1, 13)]
        return pd.DataFrame(
            {
                "codigo_ree": [1] * len(months),
                "data": [datetime(year, month, 1) for year, month, _ in months],
                "valor": [value for _, _, value in months],
            }
        )

    @staticmethod
    def _electric_case(
        tmp_path: Path,
        re_text: str,
        study_months: int | None,
        re_dat: MagicMock | None = None,
        *,
        post_study_months: int | None = None,
        start_month: int = 1,
        num_anos: int = 3,
        num_anos_pos: int = 1,
        ree: MagicMock | None = None,
    ) -> tuple[NewaveCase, NewaveIdMap]:
        case, id_map = _make_electric_re_case(
            tmp_path,
            re_text,
            re_dat=re_dat,
            ree=_valid_ree_reader() if ree is None else ree,
        )
        case.dger.ano_inicio_estudo = 2024
        case.dger.mes_inicio_estudo = start_month
        case.dger.num_anos_estudo = num_anos
        case.dger.num_anos_pos_estudo = num_anos_pos
        case.study_months = study_months
        case.post_study_months = post_study_months
        return case, id_map

    @staticmethod
    def _stages(result: ElectricConstraintResult | None) -> list[int]:
        assert result is not None
        return sorted({row["stage_id"] for row in result.bounds.to_pylist()})

    @staticmethod
    def _bounds_by_stage(
        result: ElectricConstraintResult | None, column: str
    ) -> dict[int, float]:
        assert result is not None
        return {
            row["stage_id"]: row[column]
            for row in result.bounds.to_pylist()
            if row["block_id"] == 0 and row[column] is not None
        }

    @staticmethod
    def _monthly_re_dat(base: float = 100.0) -> MagicMock:
        return _re_dat_reader(
            [
                (1, s % 12 + 1, 2024 + s // 12, s % 12 + 1, 2024 + s // 12, 0, base + s)
                for s in range(60)
            ]
        )

    @staticmethod
    def _monthly_csv(window: str = "2024/01;2028/12") -> str:
        return f"RE;1;1.0ger_usih(10)\nRE-HORIZ-PER;1;{window}\n" + "".join(
            f"RE-LIM-FORM-PER-PAT;1;{2024 + s // 12}/{s % 12 + 1:02d};"
            f"{2024 + s // 12}/{s % 12 + 1:02d};1;{s}.;{100 + s}.\n"
            for s in range(60)
        )

    @staticmethod
    def _seasonal_tail(horizon: StudyHorizon, stages: range) -> dict[int, float]:
        tail = {}
        for t in stages:
            source = horizon.post_study_source_stage(t, seasonalize=True)
            assert source is not None
            tail[t] = 10.0 + source
        return tail

    def test_curve_post_study_follows_the_window(self) -> None:
        horizon = self._horizon(20)
        study = {s: 10.0 + s for s in range(20)}

        seasonal = _vminop_pct_by_stage(self._curve(), horizon, seasonalize=True)
        frozen = _vminop_pct_by_stage(self._curve(), horizon, seasonalize=False)

        assert seasonal == study | self._seasonal_tail(horizon, range(20, 32))
        assert frozen == study | dict.fromkeys(range(20, 32), 29.0)

    def test_curve_post_study_rows_are_read_only_at_the_deck_length(self) -> None:
        deck = self._horizon()
        for seasonalize in (True, False):
            pct = _vminop_pct_by_stage(self._curve(), deck, seasonalize=seasonalize)
            assert [pct[s] for s in range(36)] == [10.0 + s for s in range(36)]
            assert [pct[t] for t in range(36, 48)] == [90.0] * 12

        horizon = self._horizon(35)
        pct = _vminop_pct_by_stage(self._curve(), horizon, seasonalize=True)

        assert pct == {s: 10.0 + s for s in range(35)} | self._seasonal_tail(
            horizon, range(35, 47)
        )
        assert 90.0 not in pct.values()

    @pytest.mark.parametrize("study_months", [None, 36])
    def test_re_dat_limits_keep_the_deck_post_study_year(
        self, tmp_path: Path, study_months: int | None
    ) -> None:
        reader = _re_dat_reader([(1, 1, 2024, 12, 2027, 0, 500.0)])
        case, id_map = self._electric_case(
            tmp_path, "RE;1;1.0ger_usih(10)\n", study_months, re_dat=reader
        )

        result = convert_electric_constraints(case, id_map)

        assert self._stages(result) == list(range(48))

    @pytest.mark.parametrize("study_months", [None, 36])
    def test_csv_limits_in_a_declared_window_keep_the_deck_post_study_year(
        self, tmp_path: Path, study_months: int | None
    ) -> None:
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n"
            "RE-HORIZ-PER;1;2024/01;2027/12\n"
            "RE-LIM-FORM-PER-PAT;1;2024/01;2027/12;1;50.;200.\n",
            study_months,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._stages(result) == list(range(48))

    @pytest.mark.parametrize("seasonalize", [True, False], ids=["seasonal", "frozen"])
    def test_curve_rows_past_the_decks_end_stay_out_of_added_months(
        self, seasonalize: bool
    ) -> None:
        horizon = self._horizon(post_study_months=24)

        pct = _vminop_pct_by_stage(
            self._curve(past_deck_end=True), horizon, seasonalize=seasonalize
        )

        assert pct == _vminop_pct_by_stage(
            self._curve(), horizon, seasonalize=seasonalize
        )
        assert sorted(pct) == list(range(60))
        assert 77.0 not in pct.values()

    @pytest.mark.parametrize("seasonalize", [True, False], ids=["seasonal", "frozen"])
    @pytest.mark.parametrize(
        ("post_study_months", "expected"),
        [
            pytest.param(
                12,
                {s: 10.0 + s for s in range(36)} | dict.fromkeys(range(36, 48), 90.0),
                id="deck-post-study",
            ),
            pytest.param(0, {s: 10.0 + s for s in range(36)}, id="one-year-less"),
        ],
    )
    def test_curve_rows_follow_the_post_study_gate(
        self, seasonalize: bool, post_study_months: int, expected: dict[int, float]
    ) -> None:
        horizon = self._horizon(post_study_months=post_study_months)

        pct = _vminop_pct_by_stage(self._curve(), horizon, seasonalize=seasonalize)

        assert pct == expected

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "cutoff", "total"),
        [
            pytest.param(None, None, 48, 48, id="deck"),
            pytest.param(36, None, 48, 48, id="n-equal-d"),
            pytest.param(None, 0, 36, 36, id="q-zero"),
            pytest.param(None, 6, 42, 42, id="q-part-year-less"),
            pytest.param(None, 12, 48, 48, id="deck-post-study"),
            pytest.param(None, 18, 48, 54, id="q-part-year-more"),
            pytest.param(None, 24, 48, 60, id="q-added"),
            pytest.param(20, None, 20, 32, id="shortened"),
            pytest.param(35, None, 35, 47, id="shortened-by-one"),
            pytest.param(20, 6, 20, 26, id="shortened-part-year"),
            pytest.param(20, 24, 20, 44, id="n-and-q-added"),
        ],
    )
    def test_re_dat_limits_follow_the_year_before_the_cutoff(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        cutoff: int,
        total: int,
    ) -> None:
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n",
            study_months,
            re_dat=self._monthly_re_dat(),
            post_study_months=post_study_months,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._bounds_by_stage(result, "bound_upper") == {
            t: 100.0 + (t if t < cutoff else cutoff - 12 + (t - cutoff) % 12)
            for t in range(total)
        }

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "row", "stages"),
        [
            pytest.param(
                None,
                24,
                (1, 1, 2024, 5, 2027, 0, 500.0),
                [*range(41), *range(48, 53)],
                id="added-months",
            ),
            pytest.param(
                20,
                None,
                (1, 1, 2024, 5, 2025, 0, 500.0),
                [*range(17), *range(20, 29)],
                id="shortened",
            ),
        ],
    )
    def test_re_dat_limits_repeat_only_the_months_their_rows_declare(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        row: tuple[int, int, int, int, int, int, float],
        stages: list[int],
    ) -> None:
        reader = _re_dat_reader([row])
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n",
            study_months,
            re_dat=reader,
            post_study_months=post_study_months,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._stages(result) == stages

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "rows", "expected"),
        [
            pytest.param(
                20,
                None,
                [(1, 3, 2025, 12, 2026, 0, 500.0)],
                dict.fromkeys(range(14, 32), 500.0),
                id="reaches-past-the-cutoff",
            ),
            pytest.param(
                20,
                None,
                [(1, 3, 2025, 11, 2025, 0, 500.0)],
                dict.fromkeys(range(14, 32), 500.0),
                id="ends-in-the-post-study",
            ),
            pytest.param(
                20,
                None,
                [(1, 3, 2024, 11, 2024, 0, 400.0), (1, 3, 2025, 11, 2025, 0, 500.0)],
                dict.fromkeys([*range(2, 11), *range(20, 23)], 400.0)
                | dict.fromkeys([*range(14, 20), *range(26, 32)], 500.0),
                id="after-an-earlier-season",
            ),
            pytest.param(
                20,
                None,
                [(1, 3, 2025, 8, 2025, 0, 500.0)],
                dict.fromkeys([*range(14, 20), *range(26, 32)], 500.0),
                id="ends-at-the-transition",
            ),
            pytest.param(
                None,
                24,
                [(1, 5, 2027, 12, 2028, 0, 500.0)],
                dict.fromkeys(range(40, 60), 500.0),
                id="added-months-reaches-past-the-deck-end",
            ),
        ],
    )
    def test_re_dat_limits_carry_a_row_that_enters_in_the_year_before(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        rows: list[tuple[int, int, int, int, int, int, float]],
        expected: dict[int, float],
    ) -> None:
        reader = _re_dat_reader(rows)
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n",
            study_months,
            re_dat=reader,
            post_study_months=post_study_months,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._bounds_by_stage(result, "bound_upper") == expected

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "row"),
        [
            pytest.param(20, None, (1, 9, 2025, 12, 2025, 0, 500.0), id="shortened"),
            pytest.param(None, 24, (1, 1, 2028, 12, 2028, 0, 500.0), id="added-months"),
            pytest.param(
                None, 0, (1, 1, 2027, 12, 2027, 0, 500.0), id="cut-post-study"
            ),
        ],
    )
    def test_re_dat_rows_dated_at_or_after_the_cutoff_leave_a_constraint_unbounded(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        row: tuple[int, int, int, int, int, int, float],
    ) -> None:
        reader = _re_dat_reader([row])
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n",
            study_months,
            re_dat=reader,
            post_study_months=post_study_months,
        )

        result = convert_electric_constraints(case, id_map)

        assert result is None

    def test_re_dat_limits_on_a_deck_shorter_than_a_year(self, tmp_path: Path) -> None:
        reader = _re_dat_reader([(1, 12, 2024, 6, 2025, 0, 300.0)])
        case, id_map = self._electric_case(
            tmp_path,
            "RE;1;1.0ger_usih(10)\n",
            None,
            re_dat=reader,
            post_study_months=12,
            start_month=12,
            num_anos=1,
            num_anos_pos=0,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._bounds_by_stage(result, "bound_upper") == dict.fromkeys(
            range(13), 300.0
        )

    @pytest.mark.parametrize(
        ("window", "expected"),
        [
            pytest.param(
                "2024/01;2028/12",
                {t: 100.0 + t for t in range(14)}
                | {t: 500.0 + t for t in range(14, 20)}
                | {t: 100.0 + t - 12 for t in range(20, 26)}
                | {t: 500.0 + t - 12 for t in range(26, 32)},
                id="window-covers-the-stage-before-the-cutoff",
            ),
            pytest.param(
                "2024/01;2025/06",
                {t: 100.0 + t for t in range(14)}
                | {t: 500.0 + t for t in range(14, 20)}
                | {t: 500.0 + t - 12 for t in range(26, 32)},
                id="window-ends-before-the-stage-before-the-cutoff",
            ),
        ],
    )
    def test_repeated_stages_choose_the_ceiling_at_their_source_stage(
        self, tmp_path: Path, window: str, expected: dict[int, float]
    ) -> None:
        case, id_map = self._electric_case(
            tmp_path,
            self._monthly_csv(window),
            20,
            re_dat=self._monthly_re_dat(base=500.0),
            ree=_valid_ree_reader(end_month=3, end_year=2025),
        )

        result = convert_electric_constraints(case, id_map)

        assert self._bounds_by_stage(result, "bound_upper") == expected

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
    def test_csv_limits_follow_the_year_before_the_cutoff(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        cutoff: int,
        total: int,
    ) -> None:
        case, id_map = self._electric_case(
            tmp_path,
            self._monthly_csv(),
            study_months,
            post_study_months=post_study_months,
        )

        result = convert_electric_constraints(case, id_map)

        def source(t: int) -> int:
            return t if t < cutoff else cutoff - 12 + (t - cutoff) % 12

        assert self._bounds_by_stage(result, "bound_upper") == {
            t: 100.0 + source(t) for t in range(total)
        }
        assert self._bounds_by_stage(result, "bound_lower") == {
            t: float(source(t)) for t in range(total)
        }

    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "num_anos_pos", "text", "stages"),
        [
            pytest.param(
                None,
                24,
                1,
                "RE-HORIZ-PER;1;2024/01;2028/12\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2027/12;1;50.;200.\n",
                list(range(60)),
                id="added-months-window-past-deck-end",
            ),
            pytest.param(
                None,
                24,
                1,
                "RE-HORIZ-PER;1;2024/01;2027/06\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2027/12;1;50.;200.\n",
                list(range(42)),
                id="added-months-window-ends-in-last-year",
            ),
            pytest.param(
                None,
                24,
                1,
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                list(range(36)),
                id="added-months-no-window",
            ),
            pytest.param(
                20,
                None,
                1,
                "RE-HORIZ-PER;1;2024/01;2025/06\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                list(range(18)),
                id="shortened-window-ends-before-the-transition",
            ),
            pytest.param(
                20,
                None,
                1,
                "RE-LIM-FORM-PER-PAT;1;2024/01;2027/12;1;50.;200.\n",
                list(range(32)),
                id="shortened-no-window",
            ),
            pytest.param(
                20,
                None,
                1,
                "RE-HORIZ-PER;1;2025/03;2028/12\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                list(range(14, 32)),
                id="shortened-window-starts-in-the-year-before",
            ),
            pytest.param(
                None,
                24,
                1,
                "RE-HORIZ-PER;1;2027/05;2028/12\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                list(range(40, 60)),
                id="added-months-window-starts-in-the-last-year",
            ),
            pytest.param(
                20,
                None,
                1,
                "RE-HORIZ-PER;1;2025/03;2025/08\n"
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                [*range(14, 20), *range(26, 32)],
                id="shortened-window-starts-in-the-year-before-and-ends-at-the-transition",
            ),
            pytest.param(
                None,
                12,
                0,
                "RE-LIM-FORM-PER-PAT;1;2024/01;2028/12;1;50.;200.\n",
                list(range(48)),
                id="no-deck-post-study-no-window",
            ),
        ],
    )
    def test_csv_limits_repeat_while_their_lifetime_covers_the_stage_before_the_cutoff(
        self,
        tmp_path: Path,
        study_months: int | None,
        post_study_months: int | None,
        num_anos_pos: int,
        text: str,
        stages: list[int],
    ) -> None:
        case, id_map = self._electric_case(
            tmp_path,
            f"RE;1;1.0ger_usih(10)\n{text}",
            study_months,
            post_study_months=post_study_months,
            num_anos_pos=num_anos_pos,
        )

        result = convert_electric_constraints(case, id_map)

        assert self._stages(result) == stages


# ---------------------------------------------------------------------------
# _cascade_sum cycle detection
# ---------------------------------------------------------------------------


def test_cascade_sum_detects_cycle() -> None:
    """A cycle in the downstream map raises BridgeError with the path."""
    from novomodelo_bridge.core.errors import BridgeError

    # Crafted cycle: 1 → 2 → 1
    downstream_map: dict[int, int | None] = {1: 2, 2: 1}
    values = {1: 10.0, 2: 20.0}

    with pytest.raises(BridgeError, match=r"Cascade cycle detected.*1.*2.*1"):
        _cascade_sum(downstream_map, values)


def test_cascade_sum_cycle_path_is_ordered_and_excludes_the_approach() -> None:
    """The message names the cycle in flow order, without the plant above it."""
    from novomodelo_bridge.core.errors import BridgeError

    downstream_map: dict[int, int | None] = {5: 1, 1: 2, 2: 3, 3: 1}

    with pytest.raises(BridgeError, match=r"detected: 1 → 2 → 3 → 1\."):
        _cascade_sum(downstream_map, {})


def test_cascade_sum_no_cycle() -> None:
    """Normal cascade without cycle works correctly."""
    # Linear cascade: 1 → 2 → 3 → None (sea sink)
    downstream_map: dict[int, int | None] = {1: 2, 2: 3, 3: None}
    values = {1: 10.0, 2: 20.0, 3: 30.0}

    result = _cascade_sum(downstream_map, values)

    # result[3] = 30, result[2] = 20 + 30 = 50, result[1] = 10 + 50 = 60
    assert result == {1: 60.0, 2: 50.0, 3: 30.0}


class TestTranslateFlowFormulas:
    """restricao-vazao.csv's RHQ formulas translated onto the case's hydro
    plants and pumping stations, and the refusal of its LPP lines."""

    # Hydros 10, 20 and 30 map to ids 0, 1 and 2.
    _ID_MAP = NewaveIdMap(subsystem_ids=[], hydro_codes=[10, 20, 30], thermal_codes=[])
    _RHQ = "&RHQ; cod_rest; formula\n"
    _LPP = (
        "&RHQ-LS-LPP-VOLI; cod_rest; indice_reta; coef_angular; coef_linear\n"
        "RHQ-LS-LPP-VOLI ; 3; 1; 0.5; 100.0\n"
        "RHQ-LS-LPP-VOLI ; 1; 2; 0.7; 80.0\n"
        "RHQ-LS-LPP-VOLI ; 1; 1; 0.5; 100.0\n"
    )

    @staticmethod
    def _case(tmp_path: Path, flow: str | None, lpp: str | None = None) -> NewaveCase:
        """A case whose restricao-vazao.csv is *flow* and whose
        restricao-vazao-limites-lpp.csv is *lpp*, each absent when ``None``."""
        paths: dict[str, Path] = {}
        for key, name, text in (
            ("restricao_vazao", "restricao-vazao.csv", flow),
            ("restricao_vazao_limites_lpp", "restricao-vazao-limites-lpp.csv", lpp),
        ):
            if text is not None:
                paths[key] = tmp_path / name
                paths[key].write_text(text, encoding="utf-8")
        return make_case(make_nw_files(tmp_path, **paths), dger=MagicMock())

    def _translate(self, tmp_path: Path, formulas: str) -> dict[int, Translation]:
        case = self._case(tmp_path, self._RHQ + formulas)
        return translate_flow_formulas(case, self._ID_MAP)

    def test_each_formula_is_translated_onto_novomodelo_ids(
        self, tmp_path: Path
    ) -> None:
        translations = self._translate(
            tmp_path,
            "RHQ ; 2; 3qtur(20) + 1.5qver(10)\nRHQ ;        1;   qdef(10) + qdef(30)\n",
        )

        assert list(translations) == [1, 2]
        assert translations[1].text == "hydro_outflow(0) + hydro_outflow(2)"
        assert translations[1].outside == ()
        assert translations[2].text == "3 * hydro_turbined(1) + 1.5 * hydro_spillage(0)"

    def test_nothing_is_translated_without_a_flow_file(self, tmp_path: Path) -> None:
        assert translate_flow_formulas(self._case(tmp_path, None), self._ID_MAP) == {}

    def test_a_plant_outside_the_case_drops_its_constraint(
        self, tmp_path: Path
    ) -> None:
        translations = self._translate(tmp_path, "RHQ ; 1; qdef(10) + qdef(99)\n")

        assert translations[1].drops_constraint
        assert [(hit.term, hit.missing) for hit in translations[1].outside] == [
            ("qdef(99)", "hydro plant")
        ]

    def test_a_pumping_term_reads_the_pumping_station_ids(self, tmp_path: Path) -> None:
        case = self._case(tmp_path, self._RHQ + "RHQ ; 1; qbom(5) - qbom(3)\n")
        stations = pd.DataFrame({"codigo_estacao": [5, 3]})
        inputs = PumpingInputs(stations=stations, limits=pd.DataFrame())

        with patch(
            "novomodelo_bridge.newave.converters.constraints.read_pumping_inputs",
            return_value=inputs,
        ):
            translations = translate_flow_formulas(case, self._ID_MAP)

        assert translations[1].text == "pumping_flow(1) - pumping_flow(0)"

    def test_a_pumping_term_without_pumping_stations_drops_its_constraint(
        self, tmp_path: Path
    ) -> None:
        translations = self._translate(tmp_path, "RHQ ; 1; qbom(5)\n")

        assert translations[1].drops_constraint
        assert [(hit.term, hit.missing) for hit in translations[1].outside] == [
            ("qbom(5)", "pumping station")
        ]

    @pytest.mark.parametrize(
        ("formula", "message"),
        [
            ("ger_usih(10)", "ger_usih(10)"),
            ("qdef(10) + demanda_sin", "demanda_sin"),
            ("qdef(10) * qdef(20)", "not linear"),
        ],
    )
    def test_a_formula_that_is_not_a_flow_formula_is_a_field_parse_error(
        self, tmp_path: Path, formula: str, message: str
    ) -> None:
        with pytest.raises(FieldParseError) as err:
            self._translate(tmp_path, f"RHQ ; 1; {formula}\n")

        assert err.value.path is not None
        assert err.value.path.endswith("restricao-vazao.csv")
        assert err.value.field == "RHQ"
        assert str(err.value).startswith("restricao-vazao.csv: RHQ 1 formula")
        assert message in str(err.value)

    def test_lpp_lines_in_the_flow_file_are_not_converted_yet(
        self, tmp_path: Path
    ) -> None:
        case = self._case(tmp_path, self._RHQ + "RHQ ; 1; qdef(10)\n" + self._LPP)

        with pytest.raises(UnsupportedSourceError) as err:
            translate_flow_formulas(case, self._ID_MAP)

        assert str(err.value) == (
            "restricao-vazao.csv: the LPP flow constraints 1, 3 (RHQ-LS-LPP-VOLI) "
            "are not converted yet"
        )
        assert err.value.path is not None
        assert err.value.path.endswith("restricao-vazao.csv")
        assert err.value.field == "RHQ-LS-LPP-VOLI"

    def test_lpp_lines_in_their_own_file_are_not_converted_yet(
        self, tmp_path: Path
    ) -> None:
        case = self._case(tmp_path, self._RHQ + "RHQ ; 1; qdef(10)\n", self._LPP)

        with pytest.raises(UnsupportedSourceError) as err:
            translate_flow_formulas(case, self._ID_MAP)

        assert "not converted yet" in str(err.value)
        assert err.value.path is not None
        assert err.value.path.endswith("restricao-vazao-limites-lpp.csv")

    def test_lpp_lines_are_refused_without_a_flow_file(self, tmp_path: Path) -> None:
        case = self._case(tmp_path, None, self._LPP)

        with pytest.raises(UnsupportedSourceError, match="not converted yet"):
            translate_flow_formulas(case, self._ID_MAP)

    def test_lpp_lines_are_refused_before_the_formulas_are_read(
        self, tmp_path: Path
    ) -> None:
        case = self._case(tmp_path, self._RHQ + "RHQ ; 1; ger_usih(10)\n", self._LPP)

        with pytest.raises(UnsupportedSourceError):
            translate_flow_formulas(case, self._ID_MAP)

    def test_the_first_file_holding_lpp_lines_is_the_one_refused(
        self, tmp_path: Path
    ) -> None:
        case = self._case(tmp_path, self._RHQ + self._LPP, self._LPP)

        with pytest.raises(UnsupportedSourceError) as err:
            translate_flow_formulas(case, self._ID_MAP)

        assert err.value.path is not None
        assert err.value.path.endswith("restricao-vazao.csv")


class TestRhqSlackCost:
    """The price of an RHQ slack, in R$/(m³/s·h): the RESTHQ price of
    penalid.dat, else the outflow-floor (VAZMIN) price, times PROD_MEDIA_SIN."""

    _RHO = 0.9  # PROD_MEDIA_SIN, MW/(m³/s)

    @staticmethod
    def _penalid_case(tmp_path: Path, prices: dict[str, float]) -> NewaveCase:
        """A case whose penalid.dat gives *prices* (R$/MWh) and whose deficit
        costs are 500 and 1000, so the hard-slack price is 10000."""
        penalid = MagicMock()
        penalid.penalidades = pd.DataFrame(
            {"variavel": list(prices), "valor_R$_MWh": list(prices.values())}
        )
        sistema = MagicMock()
        sistema.numero_patamares_deficit = 2
        sistema.custo_deficit = _make_deficit_df(n_patamares=2)
        return make_case(
            make_nw_files(tmp_path, penalid=tmp_path / "penalid.dat"),
            penalid=penalid,
            sistema=sistema,
        )

    def test_without_a_penalid_price_it_is_the_outflow_floor_price(
        self, tmp_path: Path
    ) -> None:
        case = NewaveCase.from_directory(write_rhq_overlay(tmp_path / "deck"))

        with dx.collect():
            cost = rhq_slack_cost(case, prod_media_sin=self._RHO)
            hydro = convert_penalties(
                case,
                max_accumulated_productivity=1.0,
                prod_media_sin=self._RHO,
                micro_penalties=DEFAULT_MICRO_PENALTIES,
            )["hydro"]

        assert cost == hydro["outflow_violation_below_cost"]

    @pytest.mark.parametrize(
        ("prices", "price"),
        [
            ({"RESTHQ": 5000.0}, 5000.0),
            ({"RESTHQ": 5000.0, "VAZMIN": 3000.0}, 5000.0),
            ({"VAZMIN": 3000.0}, 3000.0),
            ({"GHMIN": 3000.0}, 10000.0),
        ],
        ids=["resthq", "resthq-over-vazmin", "vazmin", "hard-slack"],
    )
    def test_the_price_is_scaled_by_the_mean_productivity(
        self, tmp_path: Path, prices: dict[str, float], price: float
    ) -> None:
        case = self._penalid_case(tmp_path, prices)

        assert rhq_slack_cost(case, prod_media_sin=self._RHO) == price * self._RHO


class TestConvertFlowConstraints:
    """restricao-vazao.csv's RHQ rows as generic constraints, converted from the
    RHQ overlay deck through the real readers."""

    _RHO = 0.9  # PROD_MEDIA_SIN, MW/(m³/s)
    _STUDY_STAGES = 53  # 2026-08 through 2030-12
    _BLOCKS = 3
    _JAN_2027, _JUN_2027, _DEC_2027 = 5, 10, 16  # stage ids

    @staticmethod
    def _csv(*lines: str) -> str:
        return "\n".join(lines) + "\n"

    @staticmethod
    def _case(
        tmp_path: Path,
        csv: str | None = None,
        *,
        individualized_end: tuple[int, int] | None = None,
        switch: int = 1,
    ) -> tuple[NewaveCase, NewaveIdMap]:
        """The RHQ overlay with *csv* as its restricao-vazao.csv, the end of
        the individualized period in ree.dat as *individualized_end* (month,
        year) and ``REST.HID. VAZAO(RHQ)`` as *switch*, each when given."""
        deck = write_rhq_overlay(tmp_path / "deck")
        if csv is not None:
            (deck / "restricao-vazao.csv").write_text(csv, encoding="utf-8")
        if individualized_end is not None:
            month, year = individualized_end
            ree = deck / "ree.dat"
            lines = ree.read_text(encoding="latin-1").splitlines()
            ree.write_text(
                "\n".join(
                    f"{line[:22]}{month:>3} {year}" if line.endswith(" 2036") else line
                    for line in lines
                )
                + "\n",
                encoding="latin-1",
            )
        write_flag(deck / "dger.dat", "REST.HID. VAZAO(RHQ)", 21, switch)
        case = NewaveCase.from_directory(deck)
        with dx.collect():
            id_map = case.id_map
        return case, id_map

    def _convert(self, case: NewaveCase, id_map: NewaveIdMap, **kwargs: object):
        with dx.collect() as collected:
            result = convert_flow_constraints(
                case, id_map, prod_media_sin=self._RHO, **kwargs
            )
        return result, {d.code: d for d in collected}

    @staticmethod
    def _stages(result: GenericConstraintResult) -> set[int]:
        return {row["stage_id"] for row in result.bounds.to_pylist()}

    def test_the_overlay_constraint_bounds_the_outflow_from_below_in_every_block(
        self, tmp_path: Path
    ) -> None:
        case, id_map = self._case(tmp_path)

        result, diagnostics = self._convert(case, id_map)

        assert result is not None
        assert "rhq-constraint-skipped" not in diagnostics
        first, second = id_map.hydro_id(20), id_map.hydro_id(21)
        price = rhq_slack_cost(case, prod_media_sin=self._RHO)
        assert result.constraints == [
            {
                "id": 0,
                "name": "RHQ_1",
                "description": "Flow constraint 1 of restricao-vazao.csv",
                "expression": f"hydro_outflow({first}) + hydro_outflow({second})",
                "slack": soft_slack(price, "per_hour"),
            }
        ]
        rows = result.bounds.to_pylist()
        assert {(row["stage_id"], row["block_id"]) for row in rows} == {
            (stage, block)
            for stage in range(self._STUDY_STAGES)
            for block in range(self._BLOCKS)
        }
        assert len(rows) == self._STUDY_STAGES * self._BLOCKS
        assert {
            (row["constraint_id"], row["bound_lower"], row["bound_upper"])
            for row in rows
        } == {(0, 125.0, None)}

    def test_a_deck_without_the_flow_file_converts_nothing(
        self, tmp_path: Path
    ) -> None:
        case = make_case(tmp_path)

        with dx.collect() as collected:
            result = convert_flow_constraints(
                case, NewaveIdMap([], [], []), prod_media_sin=self._RHO
            )

        assert result is None
        assert list(collected) == []

    def test_each_limit_side_is_written_only_where_it_is_a_number(
        self, tmp_path: Path
    ) -> None:
        csv = self._csv(
            "RHQ ; 1; qdef(20)",
            "RHQ-HORIZ-PER ; 1; 2026/08; 2030/12",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 1; 125.0; 1.1e30",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 2; ; 300.0",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 3; 50.0; 300.0",
        )
        case, id_map = self._case(tmp_path, csv)

        result, _ = self._convert(case, id_map)

        assert result is not None
        assert {
            (row["block_id"], row["bound_lower"], row["bound_upper"])
            for row in result.bounds.to_pylist()
        } == {(0, 125.0, None), (1, None, 300.0), (2, 50.0, 300.0)}

    def test_the_bounds_cover_only_the_months_of_the_horizon_row(
        self, tmp_path: Path
    ) -> None:
        csv = self._csv(
            "RHQ ; 1; qdef(20)",
            "RHQ-HORIZ-PER ; 1; 2027/01; 2027/06",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 1; 125.0; 1.1e30",
        )
        case, id_map = self._case(tmp_path, csv)

        result, _ = self._convert(case, id_map)

        assert result is not None
        assert self._stages(result) == set(range(self._JAN_2027, self._JUN_2027 + 1))

    def test_the_bounds_cover_the_study_years_without_a_horizon_row(
        self, tmp_path: Path
    ) -> None:
        csv = self._csv(
            "RHQ ; 1; qdef(20)",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2040/12; 1; 125.0; 1.1e30",
        )
        case, id_map = self._case(tmp_path, csv)

        result, _ = self._convert(case, id_map)

        assert result is not None
        assert self._stages(result) == set(range(self._STUDY_STAGES))

    def test_no_stage_is_written_from_the_end_of_the_individualized_period(
        self, tmp_path: Path
    ) -> None:
        case, id_map = self._case(tmp_path, individualized_end=(12, 2027))

        result, _ = self._convert(case, id_map)

        assert result is not None
        assert self._stages(result) == set(range(self._DEC_2027))

    def test_a_switched_off_file_is_ignored_and_reported(self, tmp_path: Path) -> None:
        case, id_map = self._case(tmp_path, switch=0)

        result, diagnostics = self._convert(case, id_map)

        assert result is None
        assert list(diagnostics) == ["dger-switch-off"]
        assert diagnostics["dger-switch-off"].severity is Severity.INFO
        assert "REST.HID. VAZAO(RHQ)" in diagnostics["dger-switch-off"].title

    def test_constraints_without_a_plant_or_a_limit_are_left_out_and_reported(
        self, tmp_path: Path
    ) -> None:
        csv = self._csv(
            "RHQ ; 1; qdef(20) + qdef(9999)",
            "RHQ ; 2; qdef(21)",
            "RHQ-HORIZ-PER ; 1; 2026/08; 2030/12",
            "RHQ-HORIZ-PER ; 2; 2026/08; 2030/12",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 1; 125.0; 300.0",
            "RHQ-LIM-FORM-PER-PAT ; 2; 2026/08; 2030/12; 1; ; 1.1e30",
            "RHQ-LIM-FORM-PER-PAT ; 2; 2026/08; 2030/12; 2; -1.1e30; 1.1e30",
            "RHQ-LIM-FORM-PER-PAT ; 2; 2026/08; 2030/12; 3; ;",
        )
        case, id_map = self._case(tmp_path, csv)

        result, diagnostics = self._convert(case, id_map)

        assert result is None
        skipped = diagnostics["rhq-constraint-skipped"]
        assert skipped.severity is Severity.WARNING
        assert skipped.category == "Special constraints"
        assert skipped.table is not None
        assert skipped.table.columns == ["Constraint", "Term", "Reason"]
        assert skipped.table.justify == ["right", "left", "left"]
        assert [list(row) for row in skipped.table.rows] == [
            [1, "qdef(9999)", "the case has no hydro plant"]
        ]
        unbounded = diagnostics["rhq-constraint-unbounded"]
        assert unbounded.severity is Severity.INFO
        assert unbounded.category == "Special constraints"
        assert unbounded.table is not None
        assert unbounded.table.columns == ["Constraint"]
        assert [list(row) for row in unbounded.table.rows] == [[2]]
        assert_no_repo_internal_leaks(list(diagnostics.values()))

    def test_a_left_out_constraint_takes_no_id(self, tmp_path: Path) -> None:
        csv = self._csv(
            "RHQ ; 1; qdef(9999)",
            "RHQ ; 2; qdef(20)",
            "RHQ ; 3; qdef(21)",
            "RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; 1; 125.0; 300.0",
            "RHQ-LIM-FORM-PER-PAT ; 3; 2026/08; 2030/12; 1; 125.0; 300.0",
        )
        case, id_map = self._case(tmp_path, csv)
        allocator = ConstraintIdAllocator(next_id=4)

        result, _ = self._convert(case, id_map, allocator=allocator)

        assert result is not None
        assert [(c["id"], c["name"]) for c in result.constraints] == [(4, "RHQ_3")]
        assert {row["constraint_id"] for row in result.bounds.to_pylist()} == {4}
        assert allocator.next_id == 5

    @pytest.mark.parametrize(
        ("row", "field"),
        [
            ("RHQ-HORIZ-PER ; 7; 2026/08; 2030/12", "RHQ-HORIZ-PER"),
            (
                "RHQ-LIM-FORM-PER-PAT ; 7; 2026/08; 2030/12; 1; 125.0; 300.0",
                "RHQ-LIM-FORM-PER-PAT",
            ),
        ],
    )
    def test_a_row_of_a_constraint_without_a_formula_is_a_field_parse_error(
        self, tmp_path: Path, row: str, field: str
    ) -> None:
        case, id_map = self._case(tmp_path, self._csv("RHQ ; 1; qdef(20)", row))

        with pytest.raises(FieldParseError) as err:
            self._convert(case, id_map)

        assert (err.value.path, err.value.field) == (
            str(tmp_path / "deck" / "restricao-vazao.csv"),
            field,
        )
        assert "constraint 7 has no formula in the file" in str(err.value)

    def test_a_limit_that_is_not_a_number_is_a_field_parse_error(
        self, tmp_path: Path
    ) -> None:
        case, id_map = self._case(tmp_path)
        limits = pd.DataFrame(
            {
                "codigo_restricao": [1],
                "data_inicio": [datetime(2026, 8, 1)],
                "data_fim": [datetime(2030, 12, 1)],
                "patamar": [1],
                "limite_inferior": ["abc"],
                "limite_superior": [None],
            }
        )

        with (
            patch.object(Restricoes, "rhq_lim_form_per_pat", return_value=limits),
            pytest.raises(FieldParseError) as err,
        ):
            self._convert(case, id_map)

        assert err.value.field == "RHQ-LIM-FORM-PER-PAT"
        assert "'abc'" in str(err.value)

    def test_a_formula_the_translation_refuses_stops_the_conversion(
        self, tmp_path: Path
    ) -> None:
        csv = self._csv("RHQ ; 1; ger_usih(20)")
        case, id_map = self._case(tmp_path, csv)

        with pytest.raises(FieldParseError) as err:
            self._convert(case, id_map)

        assert err.value.field == "RHQ"
