"""Unit tests for the source model hydro bounds converter."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.newave.horizon import study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files, modif_mock
from tests.newave.conftest import (
    _ee_expansion_case,
    _hydro_case,
    _make_cfuga_rec,
    _make_confhd_df,
    _make_dger_mock,
    _make_hidr_cadastro,
    _make_hydro_dger_mock,
    _make_ne_cadastro,
    _make_ne_confhd_df,
    _make_ne_exph_mock,
    _make_ree_df,
    _ne_filling_case,
    _ne_filling_id_map,
    _read_modif,
    assert_no_repo_internal_leaks,
)

# ---------------------------------------------------------------------------
# max_turbined_m3s envelope declaration
# ---------------------------------------------------------------------------


def _head_corrected_two_plant_cadastro() -> pd.DataFrame:
    """Two-plant cadastro with the head-correction inputs the shared "simple"
    fixture (``_make_hidr_cadastro``) lacks — ``queda_nominal_conjunto_*`` —
    so ``_operational_caps`` runs its head-corrected branch
    instead of falling back to the plain ``Σ n·q_nom`` sum.

    Both plants (USINA_A code 1, USINA_B code 2) share the same polynomial /
    machine-set / productivity numbers on a realistic ρ_esp scale (~0.009
    MW/(m³/s·m), not the toy 0.9 the shared fixture uses) so the installed-
    power cap (``cap_pinst``) stays a loose ceiling and the affinity-corrected
    flow term is what actually binds — matching the real deck behaviour the
    spike found. The only thing that varies between the two plants
    across this module's tests is whether a MODIF.DAT CFUGA record targets the
    plant, which is exactly the "with per-stage head variation" / "without"
    pairing acceptance criteria 5 and 6 need.
    """
    months = [
        "JAN",
        "FEV",
        "MAR",
        "ABR",
        "MAI",
        "JUN",
        "JUL",
        "AGO",
        "SET",
        "OUT",
        "NOV",
        "DEZ",
    ]
    base: dict[str, list] = {
        "nome_usina": ["USINA_A", "USINA_B"],
        "posto": [1, 2],
        "submercado": [1, 1],
        "empresa": [1, 1],
        "codigo_usina_jusante": [pd.NA, pd.NA],
        "desvio": [pd.NA, pd.NA],
        "volume_minimo": [100.0, 100.0],
        "volume_maximo": [1000.0, 1000.0],
        "volume_referencia": [550.0, 550.0],
        "canal_fuga_medio": [50.0, 50.0],
        "tipo_regulacao": ["M", "M"],
        "tipo_perda": [1, 1],
        "perdas": [0.0, 0.0],
        "a0_volume_cota": [300.0, 300.0],
        "a1_volume_cota": [0.1, 0.1],
        "a2_volume_cota": [0.0, 0.0],
        "a3_volume_cota": [0.0, 0.0],
        "a4_volume_cota": [0.0, 0.0],
        "produtibilidade_especifica": [0.009, 0.009],
        "numero_conjuntos_maquinas": [1, 1],
        "maquinas_conjunto_1": [1, 1],
        "maquinas_conjunto_2": [0, 0],
        "maquinas_conjunto_3": [0, 0],
        "maquinas_conjunto_4": [0, 0],
        "maquinas_conjunto_5": [0, 0],
        "potencia_nominal_conjunto_1": [1000.0, 1000.0],
        "potencia_nominal_conjunto_2": [0.0, 0.0],
        "potencia_nominal_conjunto_3": [0.0, 0.0],
        "potencia_nominal_conjunto_4": [0.0, 0.0],
        "potencia_nominal_conjunto_5": [0.0, 0.0],
        "vazao_nominal_conjunto_1": [100.0, 100.0],
        "vazao_nominal_conjunto_2": [0.0, 0.0],
        "vazao_nominal_conjunto_3": [0.0, 0.0],
        "vazao_nominal_conjunto_4": [0.0, 0.0],
        "vazao_nominal_conjunto_5": [0.0, 0.0],
        "queda_nominal_conjunto_1": [200.0, 200.0],
        "queda_nominal_conjunto_2": [0.0, 0.0],
        "queda_nominal_conjunto_3": [0.0, 0.0],
        "queda_nominal_conjunto_4": [0.0, 0.0],
        "queda_nominal_conjunto_5": [0.0, 0.0],
        "vazao_minima_historica": [0.0, 0.0],
        "teif": [0.0, 0.0],
        "ip": [0.0, 0.0],
        "fator_carga_maximo": [1.0, 1.0],
        "fator_carga_minimo": [0.0, 0.0],
    }
    for m in months:
        base[f"evaporacao_{m}"] = [0.0, 0.0]
    return pd.DataFrame(base, index=pd.Index([1, 2], name="codigo_usina"))


def _capacity_cap_rows(case, id_map: NewaveIdMap) -> list[dict]:
    """The rows of :func:`convert_per_stage_capacity_caps` for *case*."""
    from novomodelo_bridge.newave.converters.hydro import (
        convert_per_stage_capacity_caps,
    )

    table = convert_per_stage_capacity_caps(case, id_map)
    assert table is not None
    return table.to_pylist()


def _cfuga_modif_mock(code: int, *, month: int, year: int, nivel: float) -> MagicMock:
    """A MODIF.DAT mock carrying a single CFUGA record for *code* only."""
    return modif_mock((code, [_make_cfuga_rec(month=month, year=year, nivel=nivel)]))


class TestConvertHydrosMaxTurbinedEnvelope:
    """Declared ``max_turbined_m3s`` rises to cover every per-stage
    head-corrected cap ``convert_per_stage_capacity_caps`` emits for that
    hydro (novomodelo rule 43), not just the single reference-head value.

    ``124.34830115445888`` (offset from the reference ``120.26013470805694``)
    is the exact value ``_operational_caps`` returns for USINA_A's fixture with
    a CFUGA-override head of 309.25 m — cross-checked directly against that
    function in ``test_per_stage_envelope_exceeds_reference_head_value``, so a
    fixture-numbers change cannot silently desync the hard-coded expectations
    below it.
    """

    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(subsystem_ids=[1], hydro_codes=[1, 2], thermal_codes=[])

    def _case_with_cfuga_on_usina_a(self, tmp_path: Path, *, nivel: float = 30.0):
        """USINA_A (code 1) carries a CFUGA override effective from stage 0
        (month=1 matches the horizon's start month/year), so every stage of
        the 12-stage horizon picks up the override uniformly. USINA_B
        (code 2) carries none.
        """
        modif = _cfuga_modif_mock(1, month=1, year=2025, nivel=nivel)
        return _hydro_case(
            tmp_path,
            cadastro=_head_corrected_two_plant_cadastro(),
            confhd=_make_confhd_df(modified=[1]),
            rees=_make_ree_df(),
            modif=modif,
            dger=_make_hydro_dger_mock(
                start_year=2025, start_month=1, num_anos=1, num_anos_pos=0
            ),
        )

    def test_per_stage_envelope_exceeds_reference_head_value(
        self, tmp_path: Path
    ) -> None:
        """Sanity check on the fixture itself: the per-stage head-corrected cap
        this CFUGA override produces genuinely exceeds the reference-head
        value — otherwise the rest of this class would be exercising a no-op."""
        from novomodelo_bridge.newave.converters.hydro import (
            _operational_caps,
            convert_per_stage_capacity_caps,
        )

        case = self._case_with_cfuga_on_usina_a(tmp_path)
        hreg_a = _head_corrected_two_plant_cadastro().loc[1]

        reference = _operational_caps(hreg_a)[0]
        assert reference == pytest.approx(120.26013470805694)

        per_stage = _operational_caps(hreg_a, canal_fuga_override=30.0)[0]
        assert per_stage == pytest.approx(124.34830115445888)

        table = convert_per_stage_capacity_caps(case, self._make_id_map())
        assert table is not None
        rows = [r for r in table.to_pylist() if r["hydro_id"] == 0]
        assert len(rows) == 12  # every stage of the 1-year horizon
        for row in rows:
            assert row["max_turbined_m3s"] == pytest.approx(per_stage)
        assert rows[0]["max_turbined_m3s"] > reference

    def test_tailrace_override_keeps_the_mean_forebay_of_a_reservoir_plant(
        self, tmp_path: Path
    ) -> None:
        """Under CFUGA an ``M`` plant's head is still the mean cota over
        ``[V_min, V_65]`` (``300 + 0.1 · 392.5``), not the cota at ``V_65``."""
        table = _capacity_cap_rows(
            self._case_with_cfuga_on_usina_a(tmp_path), self._make_id_map()
        )
        head = 300.0 + 0.1 * (100.0 + 685.0) / 2.0 - 30.0
        assert [r["max_turbined_m3s"] for r in table if r["hydro_id"] == 0] == [
            pytest.approx(100.0 * (head / 200.0) ** 0.5)
        ] * 12

    def test_seasonal_reference_volume_leaves_the_turbined_cap(
        self, tmp_path: Path
    ) -> None:
        """A ``volref_saz.dat`` row moves the productivity, never the cap: every
        stage's turbined limit stays at the declared reference-head value."""
        from novomodelo_bridge.newave.converters.hydro import (
            _operational_caps,
            convert_hydros,
        )

        volref = pd.DataFrame(
            {
                "codigo_usina": [1] * 12,
                "nome_usina": ["USINA_A"] * 12,
                "mes": list(range(1, 13)),
                "valor": [75.0 * m for m in range(1, 13)],
            }
        )
        case = _hydro_case(
            tmp_path,
            cadastro=_head_corrected_two_plant_cadastro(),
            confhd=_make_confhd_df(),
            rees=_make_ree_df(),
            volref_volumes=volref,
            volref_saz=tmp_path / "volref_saz.dat",
            dger=_make_hydro_dger_mock(
                start_year=2025, start_month=1, num_anos=1, num_anos_pos=0
            ),
        )

        rows = _capacity_cap_rows(case, self._make_id_map())
        hydros = convert_hydros(case, self._make_id_map())["hydros"]
        for hydro in hydros:
            declared = hydro["generation"]["max_turbined_m3s"]
            assert {
                r["max_turbined_m3s"] for r in rows if r["hydro_id"] == hydro["id"]
            } == {declared}
        assert hydros[0]["generation"]["max_turbined_m3s"] == pytest.approx(
            _operational_caps(_head_corrected_two_plant_cadastro().loc[1])[0]
        )

    def test_declared_value_raised_to_per_stage_envelope(self, tmp_path: Path) -> None:
        """The declared value equals ``max(reference, per-stage max)``."""
        from novomodelo_bridge.newave.converters.hydro import convert_hydros

        case = self._case_with_cfuga_on_usina_a(tmp_path)
        result = convert_hydros(case, self._make_id_map())
        hydro_a = next(h for h in result["hydros"] if h["name"] == "USINA_A")

        assert hydro_a["generation"]["max_turbined_m3s"] == pytest.approx(
            124.34830115445888
        )

    def test_mirror_group_matches_raised_declared_value(self, tmp_path: Path) -> None:
        """The mirror unit group still carries the SAME (now-raised)
        value as ``generation.max_turbined_m3s`` — rule 41's mirror invariant
        holds at the envelope value, not just at the un-raised reference."""
        from novomodelo_bridge.newave.converters.hydro import convert_hydros

        case = self._case_with_cfuga_on_usina_a(tmp_path)
        result = convert_hydros(case, self._make_id_map())
        hydro_a = next(h for h in result["hydros"] if h["name"] == "USINA_A")

        assert hydro_a["unit_groups"][0]["max_turbined_m3s"] == pytest.approx(
            hydro_a["generation"]["max_turbined_m3s"]
        )

    def test_plant_without_per_stage_variation_keeps_reference_value(
        self, tmp_path: Path
    ) -> None:
        """USINA_B carries no CFUGA/CMONT override, so it is
        absent from the envelope and keeps its un-raised reference-head value
        — the CFUGA override on its sibling USINA_A must not leak into it."""
        from novomodelo_bridge.newave.converters.hydro import (
            _operational_caps,
            convert_hydros,
        )

        case = self._case_with_cfuga_on_usina_a(tmp_path)
        hreg_b = _head_corrected_two_plant_cadastro().loc[2]
        expected_b = _operational_caps(hreg_b)[0]

        result = convert_hydros(case, self._make_id_map())
        hydro_b = next(h for h in result["hydros"] if h["name"] == "USINA_B")

        assert hydro_b["generation"]["max_turbined_m3s"] == pytest.approx(expected_b)
        assert hydro_b["unit_groups"][0]["max_turbined_m3s"] == pytest.approx(
            expected_b
        )

    def test_no_overrides_anywhere_keeps_declared_value_unchanged(
        self, tmp_path: Path
    ) -> None:
        """A hydro case with no MODIF at all (the common case) must declare
        exactly the reference-head value — the envelope lookup is a pure no-op
        when every stage's turbined cap is that same value."""
        from novomodelo_bridge.newave.converters.hydro import (
            _operational_caps,
            convert_hydros,
        )

        case = _hydro_case(
            tmp_path,
            cadastro=_head_corrected_two_plant_cadastro(),
            confhd=_make_confhd_df(),
            rees=_make_ree_df(),
            dger=_make_hydro_dger_mock(
                start_year=2025, start_month=1, num_anos=1, num_anos_pos=0
            ),
        )
        hreg_a = _head_corrected_two_plant_cadastro().loc[1]
        expected_a = _operational_caps(hreg_a)[0]

        result = convert_hydros(case, self._make_id_map())
        hydro_a = next(h for h in result["hydros"] if h["name"] == "USINA_A")
        assert hydro_a["generation"]["max_turbined_m3s"] == pytest.approx(expected_a)

    def test_per_stage_hydro_bounds_rows_unaffected_by_the_declared_envelope(
        self, tmp_path: Path
    ) -> None:
        """LP-neutrality: the per-stage rows
        ``convert_per_stage_capacity_caps`` emits for ``hydro_bounds.parquet``
        are IDENTICAL whether or not ``convert_hydros``'s envelope-raising
        declaration already ran against an equivalent case — it only ever
        raises the entity-level declaration, never the per-stage table. Two independently-built (but data-identical) cases
        isolate this: one has ``convert_hydros`` run against it FIRST, the
        other never sees ``convert_hydros`` at all, and the per-stage tables
        must still match row for row."""
        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydros,
            convert_per_stage_capacity_caps,
        )

        id_map = self._make_id_map()

        case_without_declaration = self._case_with_cfuga_on_usina_a(tmp_path)
        caps_without_declaration = convert_per_stage_capacity_caps(
            case_without_declaration, id_map
        )
        assert caps_without_declaration is not None
        rows_without_declaration = [
            r for r in caps_without_declaration.to_pylist() if r["hydro_id"] == 0
        ]

        case_with_declaration = self._case_with_cfuga_on_usina_a(tmp_path)
        convert_hydros(case_with_declaration, id_map)  # exercises the raise
        caps_with_declaration = convert_per_stage_capacity_caps(
            case_with_declaration, id_map
        )
        assert caps_with_declaration is not None
        rows_with_declaration = [
            r for r in caps_with_declaration.to_pylist() if r["hydro_id"] == 0
        ]

        assert len(rows_without_declaration) == len(rows_with_declaration) == 12
        assert rows_without_declaration == rows_with_declaration
        assert all(
            r["max_turbined_m3s"] == pytest.approx(124.34830115445888)
            for r in rows_with_declaration
        )


class TestPerStageTurbinedEnvelopeHelper:
    """Unit tests for ``_per_stage_turbined_envelope`` in isolation, via a
    mocked ``convert_per_stage_capacity_caps`` — the real head physics
    are covered end-to-end by ``TestConvertHydrosMaxTurbinedEnvelope``; this
    class only checks the max-per-hydro-id aggregation contract."""

    def test_empty_dict_when_table_is_none(self) -> None:
        from novomodelo_bridge.newave.converters.hydro import (
            _per_stage_turbined_envelope,
        )

        with patch(
            "novomodelo_bridge.newave.converters.hydro.bounds.convert_per_stage_capacity_caps",
            return_value=None,
        ):
            envelope = _per_stage_turbined_envelope(MagicMock(), MagicMock())

        assert envelope == {}

    def test_max_per_hydro_id_across_stages(self) -> None:
        from novomodelo_bridge.newave.converters.hydro import (
            _per_stage_turbined_envelope,
        )

        table = pa.table(
            {
                "hydro_id": pa.array([0, 0, 0, 1, 1], type=pa.int32()),
                "stage_id": pa.array([0, 1, 2, 0, 1], type=pa.int32()),
                "max_turbined_m3s": pa.array(
                    [100.0, 150.0, 120.0, 30.0, 45.0], type=pa.float64()
                ),
            }
        )
        with patch(
            "novomodelo_bridge.newave.converters.hydro.bounds.convert_per_stage_capacity_caps",
            return_value=table,
        ):
            envelope = _per_stage_turbined_envelope(MagicMock(), MagicMock())

        assert envelope == {0: 150.0, 1: 45.0}


class TestConvertStorageBoundsPostStudy:
    """Per-quantity post-study extrapolation in convert_storage_bounds.

    VMINT/VMAXT repeat the last study year's seasonal pattern only when their
    dger ``sazonaliza_*`` flag is set; outflow (VAZMINT) and turbined
    (TURBMINT/TURBMAXT) have no flag and freeze the last study stage value.
    """

    def _run(
        self,
        tmp_path,
        overrides,
        *,
        vmaxt_flag=1,
        vmint_flag=1,
        vol_min=0.0,
        vol_max=100.0,
        ghmin_present=False,
        **dger_flags,
    ):
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        # start_month=1, 1 study year → study_months=12 (Jan–Dec); 1 post-study
        # year → stages 12–23 (Jan–Dec again).
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2024
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 1
        mock_dger.num_anos_pos_estudo = 1
        mock_dger.sazonaliza_vmaxt = vmaxt_flag
        mock_dger.sazonaliza_vmint = vmint_flag
        for name, value in dger_flags.items():
            setattr(mock_dger, name, value)

        confhd_df = pd.DataFrame(
            {
                "codigo_usina": [10],
                "usina_existente": ["EX"],
                "nome_usina": ["TEST"],
            }
        )
        mock_confhd = MagicMock()
        mock_confhd.usinas = confhd_df
        cadastro = pd.DataFrame(
            {"volume_minimo": [vol_min], "volume_maximo": [vol_max]}, index=[10]
        )
        id_map = MagicMock()
        id_map.hydro_id = lambda c: 0

        case = make_case(
            make_nw_files(
                tmp_path,
                modif=tmp_path / "modif.dat",
                ghmin=(tmp_path / "ghmin.dat") if ghmin_present else None,
            ),
            dger=mock_dger,
            confhd=mock_confhd,
        )
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=cadastro,
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._extract_temporal_overrides",
                return_value={10: overrides},
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={},
            ),
        ):
            tbl = convert_storage_bounds(case, id_map)
        return None if tbl is None else tbl.to_pandas().set_index("stage_id")

    def test_outflow_freezes_post_study(self, tmp_path) -> None:
        """VAZMINT (no flag) freezes the post-study tail at last study Dec."""
        overrides = [
            {
                "type": "VAZMINT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 10.0,
            },
            {
                "type": "VAZMINT",
                "period": None,
                "year": 2024,
                "month": 12,
                "value": 120.0,
            },
        ]
        df = self._run(tmp_path, overrides)
        # Study: Jan–Nov step-carry 10, Dec=120.
        assert df.loc[0, "min_outflow_m3s"] == pytest.approx(10.0)
        assert df.loc[11, "min_outflow_m3s"] == pytest.approx(120.0)
        # Post-study (12–23): all frozen at Dec=120, NOT the seasonal Jan=10.
        for s in range(12, 24):
            assert df.loc[s, "min_outflow_m3s"] == pytest.approx(120.0)

    def test_turbined_min_freezes_post_study(self, tmp_path) -> None:
        """TURBMINT (no flag) freezes the post-study tail."""
        overrides = [
            {
                "type": "TURBMINT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 5.0,
            },
            {
                "type": "TURBMINT",
                "period": None,
                "year": 2024,
                "month": 12,
                "value": 50.0,
            },
        ]
        df = self._run(tmp_path, overrides)
        assert df.loc[11, "min_turbined_m3s"] == pytest.approx(50.0)
        for s in range(12, 24):
            assert df.loc[s, "min_turbined_m3s"] == pytest.approx(50.0)

    def test_vmaxt_seasonalizes_when_flag_set(self, tmp_path) -> None:
        """VMAXT with sazonaliza_vmaxt=1 repeats the seasonal pattern."""
        overrides = [
            {"type": "VMAXT", "period": None, "year": 2024, "month": 1, "value": 50.0},
            {"type": "VMAXT", "period": None, "year": 2024, "month": 12, "value": 80.0},
        ]
        df = self._run(tmp_path, overrides, vmaxt_flag=1)
        # vol_min=0, useful=100 → pct == hm3. Study Jan=50, Dec=80.
        assert df.loc[0, "max_storage_hm3"] == pytest.approx(50.0)
        assert df.loc[11, "max_storage_hm3"] == pytest.approx(80.0)
        # Post-study seasonal: stage 12 (Jan) keeps 50, stage 23 (Dec) keeps 80.
        assert df.loc[12, "max_storage_hm3"] == pytest.approx(50.0)
        assert df.loc[23, "max_storage_hm3"] == pytest.approx(80.0)

    def test_vmaxt_freezes_when_flag_clear(self, tmp_path) -> None:
        """VMAXT with sazonaliza_vmaxt=0 freezes the post-study tail."""
        overrides = [
            {"type": "VMAXT", "period": None, "year": 2024, "month": 1, "value": 50.0},
            {"type": "VMAXT", "period": None, "year": 2024, "month": 12, "value": 80.0},
        ]
        df = self._run(tmp_path, overrides, vmaxt_flag=0)
        # Post-study frozen at Dec=80, NOT seasonal Jan=50.
        assert df.loc[12, "max_storage_hm3"] == pytest.approx(80.0)
        assert df.loc[23, "max_storage_hm3"] == pytest.approx(80.0)

    def test_turbining_switch_drops_the_direction_it_excludes(self, tmp_path) -> None:
        """``REST. TURBINAMENTO = 2`` keeps TURBMAXT and drops TURBMINT, with
        one INFO diagnostic naming the dropped records."""
        overrides = [
            {
                "type": "TURBMAXT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 400.0,
            },
            {
                "type": "TURBMINT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 20.0,
            },
        ]
        with dx.collect() as collected:
            df = self._run(tmp_path, overrides, restricao_turbinamento=2)
        assert df is not None
        assert df.loc[0, "max_turbined_m3s"] == pytest.approx(400.0)
        assert pd.isna(df.loc[0, "min_turbined_m3s"])
        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "TURBMINT" in collected[0].title

    def test_min_outflow_switch_drops_vazmint(self, tmp_path) -> None:
        """``DESCONSIDERA VAZMIN = 1`` leaves no per-stage outflow floor."""
        overrides = [
            {"type": "VAZMINT", "period": None, "year": 2024, "month": 1, "value": 10.0}
        ]
        with dx.collect() as collected:
            df = self._run(tmp_path, overrides, desconsidera_vazao_minima=1)
        assert df is None
        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "minimum outflow" in collected[0].title

    def test_switched_off_ghmin_is_reported(self, tmp_path) -> None:
        overrides = [
            {"type": "VAZMINT", "period": None, "year": 2024, "month": 1, "value": 10.0}
        ]
        with dx.collect() as collected:
            self._run(tmp_path, overrides, ghmin_present=True, considera_ghmin=0)
        assert [d.code for d in collected] == ["dger-switch-off"]
        assert "ghmin.dat" in collected[0].title

    def test_volume_unit_selects_hm3_or_percent_of_useful(self, tmp_path) -> None:
        """Unit ``h`` is absolute hm³; ``%`` (and no unit) is a share of the
        useful volume on top of the minimum."""
        overrides = [
            {
                "type": "VMAXT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 250.0,
                "unit": "h",
            },
            {
                "type": "VMINT",
                "period": None,
                "year": 2024,
                "month": 1,
                "value": 10.0,
                "unit": "%",
            },
            {"type": "VMINT", "period": None, "year": 2024, "month": 6, "value": 25.0},
        ]
        df = self._run(tmp_path, overrides, vol_min=100.0, vol_max=300.0)
        assert df.loc[0, "max_storage_hm3"] == pytest.approx(250.0)
        assert df.loc[0, "min_storage_hm3"] == pytest.approx(120.0)
        assert df.loc[5, "min_storage_hm3"] == pytest.approx(150.0)


class TestConvertStorageBoundsVazmaxt:
    """``VAZMAXT`` records become the per-stage ``max_outflow_m3s`` of
    ``hydro_bounds.parquet`` when ``REST. DEFL. MAXIMA`` is on, from the
    record's month until the plant's next one; the horizon is Jan-2024 with 12
    study stages and 12 post-study stages."""

    _USINA_A = " USINA      1                               USINA_A"
    _TURBMAXT = " TURBMAXT".ljust(10) + " 3 2024  400.0"

    @staticmethod
    def _line(record: str, month: int, year: int, value: float) -> str:
        return f" {record}".ljust(10) + f"{month:2d} {year:4d} {value:7.1f}"

    def _id_map(self) -> NewaveIdMap:
        return NewaveIdMap(subsystem_ids=[1], hydro_codes=[1, 2], thermal_codes=[])

    def _case(self, tmp_path, *lines: str, restricao_defluencia: int | None = 1):
        hidr = MagicMock()
        hidr.cadastro = _make_hidr_cadastro()
        confhd = MagicMock()
        confhd.usinas = _make_confhd_df(modified=[1])
        ree = MagicMock()
        ree.rees = _make_ree_df()
        dger = _make_hydro_dger_mock(
            start_year=2024, start_month=1, num_anos=1, num_anos_pos=1
        )
        dger.restricao_defluencia = restricao_defluencia
        return make_case(
            make_nw_files(tmp_path, modif=tmp_path / "modif.dat"),
            hidr=hidr,
            confhd=confhd,
            ree=ree,
            dger=dger,
            modif=_read_modif(tmp_path, self._USINA_A, *lines),
            exph=None,
        )

    def _bounds(self, case) -> pa.Table | None:
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        return convert_storage_bounds(case, self._id_map())

    def _caps(self, table: pa.Table, column: str = "max_outflow_m3s") -> list:
        """The plant's ``column`` on each of the 24 stages, ``None`` where
        the table carries no value."""
        hydro_id = self._id_map().hydro_id(1)
        by_stage = {
            row["stage_id"]: row[column]
            for row in table.to_pylist()
            if row["hydro_id"] == hydro_id
        }
        return [by_stage.get(stage) for stage in range(24)]

    def test_each_record_holds_from_its_month_until_the_next(self, tmp_path) -> None:
        case = self._case(
            tmp_path,
            self._line("VAZMAXT", 3, 2024, 300.0),
            self._line("VAZMAXT", 6, 2024, 250.0),
        )
        table = self._bounds(case)
        assert table is not None
        assert self._caps(table) == [None, None, 300.0, 300.0, 300.0] + [250.0] * 19

    @pytest.mark.parametrize("switch", [0, None], ids=["zero", "missing"])
    def test_switch_off_leaves_the_records_out_and_names_the_plant(
        self, tmp_path, switch
    ) -> None:
        case = self._case(
            tmp_path,
            self._line("VAZMAXT", 3, 2024, 300.0),
            self._TURBMAXT,
            restricao_defluencia=switch,
        )
        with dx.collect() as collected:
            table = self._bounds(case)
        assert table is not None
        assert "max_outflow_m3s" not in table.column_names
        [diag] = [d for d in collected if d.code == "dger-switch-off"]
        assert diag.severity is Severity.INFO
        assert "REST. DEFL. MAXIMA = 0" in diag.title
        assert diag.table is not None
        assert diag.table.columns == ["Code", "Name"]
        assert diag.table.rows == [[1, "USINA_A"]]

    def test_a_no_limit_record_ends_the_earlier_cap(self, tmp_path) -> None:
        case = self._case(
            tmp_path,
            self._line("VAZMAXT", 3, 2024, 300.0),
            self._line("VAZMAXT", 5, 2024, 99999.0),
        )
        table = self._bounds(case)
        assert table is not None
        assert self._caps(table) == [None, None, 300.0, 300.0] + [None] * 20

    def test_a_deck_without_vazmaxt_keeps_the_schema(self, tmp_path) -> None:
        table = self._bounds(self._case(tmp_path, self._TURBMAXT))
        assert table is not None
        assert (
            table.column_names
            == TestConvertStorageBoundsMaxGenColumn._EXPECTED_8_COLUMNS
        )

    def test_a_cap_below_the_stage_floor_is_raised_to_it_with_a_warning(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.core.emission_checks import (
            clamp_hydro_bounds_to_declared,
        )
        from novomodelo_bridge.newave.converters.hydro import convert_hydros

        case = self._case(
            tmp_path,
            self._line("VAZMINT", 3, 2024, 120.0),
            self._line("VAZMINT", 7, 2024, 10.0),
            self._line("VAZMAXT", 3, 2024, 100.0),
            self._line("VAZMAXT", 7, 2024, 400.0),
        )
        id_map = self._id_map()
        table = self._bounds(case)
        assert table is not None
        assert self._caps(table)[2:8] == [100.0] * 4 + [400.0] * 2

        with dx.collect() as collected:
            hydros = convert_hydros(case, id_map)
            clamped = clamp_hydro_bounds_to_declared(
                hydros,
                table,
                source_codes={id_map.hydro_id(1): 1, id_map.hydro_id(2): 2},
                raise_to_minimum=True,
            )
        assert clamped is not None
        assert self._caps(clamped)[2:8] == [120.0] * 4 + [400.0] * 2
        [diag] = [
            d for d in collected if d.code == "hydro-bounds-raised-to-declared-minimum"
        ]
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [1, "USINA_A", "Max outflow (m³/s)", "2-5", 100.0, 120.0]
        ]


class TestConvertStorageBoundsMaxGenColumn:
    """The ``max_generation_mw`` column is gated on filling plants.

    EX-only cases (no ``NE``-with-filling plant) keep the existing 8-column
    schema byte-identical; a case with a filling plant gains a 9th
    ``max_generation_mw`` float64 column that is all-null until the ramp branch
    populates the per-stage ramp caps.
    """

    _EXPECTED_8_COLUMNS = [
        "hydro_id",
        "stage_id",
        "min_storage_hm3",
        "max_storage_hm3",
        "min_turbined_m3s",
        "max_turbined_m3s",
        "min_outflow_m3s",
        "min_generation_mw",
    ]

    def _run_ex_only(self, tmp_path):
        """An EX-only case (no exph) with one GHMIN row, mirroring ``_run``."""
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2024
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 1
        mock_dger.num_anos_pos_estudo = 0
        mock_dger.sazonaliza_vmaxt = 1
        mock_dger.sazonaliza_vmint = 1

        confhd_df = pd.DataFrame(
            {
                "codigo_usina": [10],
                "usina_existente": ["EX"],
                "nome_usina": ["TEST"],
            }
        )
        mock_confhd = MagicMock()
        mock_confhd.usinas = confhd_df
        cadastro = pd.DataFrame(
            {"volume_minimo": [0.0], "volume_maximo": [100.0]}, index=[10]
        )
        id_map = MagicMock()
        id_map.hydro_id = lambda c: 0

        case = make_case(
            make_nw_files(tmp_path),
            dger=mock_dger,
            confhd=mock_confhd,
            exph=None,
        )
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=cadastro,
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={10: {0: 100.0}},
            ),
        ):
            return convert_storage_bounds(case, id_map)

    def _run_filling(self, tmp_path):
        """A filling case (JURUENA via exph) with one GHMIN row on an EX plant.

        ``convert_storage_bounds`` needs at least one per-stage override/GHMIN
        row to emit any table, so a synthetic GHMIN entry for EX plant 1 is
        supplied. The non-empty ``filling_codes`` (309) is what gates the
        column on.
        """
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        case = _ne_filling_case(tmp_path)
        id_map = _ne_filling_id_map()
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=_make_ne_cadastro(),
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={1: {0: 100.0}},
            ),
        ):
            return convert_storage_bounds(case, id_map)

    def test_ex_only_case_omits_max_generation_column(self, tmp_path) -> None:
        """EX-only case keeps exactly the 8 existing columns, no max_generation."""
        tbl = self._run_ex_only(tmp_path)
        assert tbl is not None
        assert tbl.column_names == self._EXPECTED_8_COLUMNS
        assert "max_generation_mw" not in tbl.column_names

    def test_filling_case_includes_max_generation_column(self, tmp_path) -> None:
        """A filling plant adds a float64 max_generation_mw column after min_gen."""
        tbl = self._run_filling(tmp_path)
        assert tbl is not None
        assert "max_generation_mw" in tbl.column_names
        assert tbl.schema.field("max_generation_mw").type == pa.float64()
        # Positioned immediately after min_generation_mw.
        names = tbl.column_names
        assert names[names.index("min_generation_mw") + 1] == "max_generation_mw"

    def test_max_generation_populated_for_filling_ramp_rows(self, tmp_path) -> None:
        """The column is populated for JURUENA's ramp rows.

        The ramp branch emits explicit ``0.0`` caps for JURUENA's
        pre-operating stages (0–3) while the non-ramp GHMIN row (EX plant 1)
        keeps ``max_generation_mw`` null: exactly the GHMIN row is null and the
        JURUENA ramp rows carry ``0.0``.
        """
        tbl = self._run_filling(tmp_path)
        assert tbl is not None
        assert tbl.num_rows > 0
        col = tbl.column("max_generation_mw")
        # Only the single non-ramp GHMIN row is null; the rest are populated.
        assert col.null_count == 1
        assert col.null_count < tbl.num_rows


class TestConvertStorageBoundsRamp:
    """The filling-plant unit-ramp branch in ``convert_storage_bounds``.

    A ``NE``-with-filling plant (JURUENA, code 309) operates from its
    ``entry_stage_id`` but its turbine / generation capacity is whatever
    generating units are online. The branch exports EXPLICIT 0/reduced caps over
    the full pre-operating window ``[0, full_online_sid)`` (clamped to the
    horizon) so the parquet carries the true 0→full profile for plottability;
    this matches novomodelo's internal PreFilling/Filling forcing and leaves the
    simulation unchanged. Under the Sep-2024 3-year horizon JURUENA's filling
    completes at ``entry_sid == 2`` and both units enter Jan 2025 (stage 4), so
    stages 0–3 have zero online machines (explicit ``0.0`` caps) and there is no
    override row at stage 4+ (the base ``hydros.json`` caps apply).
    """

    def _run_juruena(self, tmp_path, *, duracao: int = 1):
        """Run ``convert_storage_bounds`` for the JURUENA filling case.

        ``_read_ghmin_per_stage`` is patched to ``{}`` so the table contains only
        the ramp rows (no GHMIN/MODIF rows to filter past).
        """
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        case = _ne_filling_case(tmp_path, duracao=duracao)
        id_map = _ne_filling_id_map()
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=_make_ne_cadastro(),
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={},
            ),
        ):
            tbl = convert_storage_bounds(case, id_map)
        return tbl, id_map.hydro_id(309)

    def test_juruena_emits_zero_cap_ramp_rows_through_filling_and_idle(
        self, tmp_path
    ) -> None:
        """JURUENA emits 0-cap rows for the whole pre-operating window (stages 0–3).

        The full pre-operating window ``[0, full_online_sid)`` covers PreFilling/
        Filling (stages 0, 1) and the operating-but-idle ramp (stages 2, 3); every
        row has all caps ``0.0`` (no units online before stage 4).
        """
        tbl, juruena_id = self._run_juruena(tmp_path)
        assert tbl is not None
        df = tbl.to_pandas()
        jur = df[df["hydro_id"] == juruena_id].sort_values("stage_id")
        assert list(jur["stage_id"]) == [0, 1, 2, 3]
        for col in ("max_turbined_m3s", "max_generation_mw", "min_generation_mw"):
            assert list(jur[col]) == [0.0, 0.0, 0.0, 0.0], col

    def test_juruena_no_ramp_row_at_full_online_stage(self, tmp_path) -> None:
        """No JURUENA ramp row at stage 4+ (both units online ⇒ base caps apply)."""
        tbl, juruena_id = self._run_juruena(tmp_path)
        assert tbl is not None
        df = tbl.to_pandas()
        jur = df[df["hydro_id"] == juruena_id]
        assert not (jur["stage_id"] >= 4).any()

    def test_juruena_ramp_rows_have_null_storage_and_outflow(self, tmp_path) -> None:
        """JURUENA ramp rows (stages 0–3) leave storage/turbined/outflow null."""
        tbl, juruena_id = self._run_juruena(tmp_path)
        assert tbl is not None
        df = tbl.to_pandas()
        jur = df[df["hydro_id"] == juruena_id]
        for col in (
            "min_storage_hm3",
            "max_storage_hm3",
            "min_turbined_m3s",
            "min_outflow_m3s",
        ):
            assert jur[col].isna().all(), col

    def test_filling_past_horizon_emits_zero_caps_all_in_study_stages(
        self, tmp_path
    ) -> None:
        """A plant entering at/after the horizon emits 0 caps for ALL in-study stages.

        Mirrors ``test_ne_plant_filling_past_horizon_no_crash``: a 3-stage horizon
        (Oct 2024 start) with ``duracao=6`` pushes ``entry_sid == 6 > total_stages
        (3)`` — the plant never operates in-study, so the full pre-operating window
        ``[0, full_online_sid)`` clamps to ``[0, total_stages)`` and every in-study
        stage (0, 1, 2) gets an explicit ``0.0``-cap row. No row is emitted at/past
        the horizon (no stage_id ≥ 3) and the clamp prevents the
        IndexError.
        """
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        case = _hydro_case(
            tmp_path,
            cadastro=_make_ne_cadastro(),
            confhd=_make_ne_confhd_df(),
            dger=_make_hydro_dger_mock(
                start_year=2024, start_month=10, num_anos=1, num_anos_pos=0
            ),
            exph=_make_ne_exph_mock(duracao=6, volume_morto=0.0),
        )
        id_map = _ne_filling_id_map()
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=_make_ne_cadastro(),
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={},
            ),
        ):
            # Must not raise an IndexError; the clamp keeps every emitted
            # stage in-study.
            tbl = convert_storage_bounds(case, id_map)
        assert tbl is not None
        df = tbl.to_pandas()
        jur = df[df["hydro_id"] == id_map.hydro_id(309)].sort_values("stage_id")
        # total_stages == 3 ⇒ explicit 0-cap rows for stages 0, 1, 2; none ≥ 3.
        assert list(jur["stage_id"]) == [0, 1, 2]
        for col in ("max_turbined_m3s", "max_generation_mw", "min_generation_mw"):
            assert list(jur[col]) == [0.0, 0.0, 0.0], col
        assert not (df["stage_id"] >= 3).any()

    def test_reduced_caps_partial_online(self) -> None:
        """``_reduced_caps`` rises monotonically as machine groups come online.

        A 2-conjunto cadastro with the head columns absent forces the simple
        ``Σ n·p_nom`` / ``Σ n·q_nom`` fallback (no head correction, no
        availability derating with ``teif == ip == 0``), giving hand-computable
        caps: conjunto 1 = 2 units × (50 m³/s, 100 MW); conjunto 2 = 3 units ×
        (80 m³/s, 200 MW).
        """
        from novomodelo_bridge.newave.converters.hydro import _reduced_caps

        hreg = pd.Series(
            {
                "numero_conjuntos_maquinas": 2,
                "maquinas_conjunto_1": 2,
                "maquinas_conjunto_2": 3,
                "potencia_nominal_conjunto_1": 100.0,
                "potencia_nominal_conjunto_2": 200.0,
                "vazao_nominal_conjunto_1": 50.0,
                "vazao_nominal_conjunto_2": 80.0,
                "teif": 0.0,
                "ip": 0.0,
            }
        )
        # No machines online ⇒ both caps are an explicit zero.
        assert _reduced_caps(hreg, {}) == (0.0, 0.0)
        # Only conjunto 1 online: 2×50 = 100 m³/s, 2×100 = 200 MW.
        assert _reduced_caps(hreg, {1: 2}) == (100.0, 200.0)
        # Both groups online: 100 + 3×80 = 340 m³/s, 200 + 3×200 = 800 MW.
        assert _reduced_caps(hreg, {1: 2, 2: 3}) == (
            340.0,
            800.0,
        )
        # Generation cap rises monotonically as units come online.
        mgs = [_reduced_caps(hreg, online)[1] for online in ({}, {1: 2}, {1: 2, 2: 3})]
        assert mgs == sorted(mgs)
        assert mgs[0] < mgs[1] < mgs[2]

    def test_reduced_caps_rate_the_online_machines_at_the_operating_head(
        self,
    ) -> None:
        """The turbined ramp cap is the head-corrected engolimento of the online
        machines and the generation cap their available power."""
        from novomodelo_bridge.newave.converters.hydro import (
            _operational_caps,
            _reduced_caps,
        )

        hreg = _head_corrected_two_plant_cadastro().loc[1].copy()
        hreg["maquinas_conjunto_1"] = 3
        hreg["teif"] = 5.0
        hreg["ip"] = 2.0
        online = {1: 2}
        availability = 0.95 * 0.98

        max_turbined, max_generation = _reduced_caps(hreg, online)

        hreg_online = hreg.copy()
        hreg_online["maquinas_conjunto_1"] = 2
        assert max_turbined == pytest.approx(_operational_caps(hreg_online)[0])
        assert max_turbined != pytest.approx(
            2 * float(hreg["vazao_nominal_conjunto_1"]) * availability
        )
        assert max_generation == pytest.approx(
            2 * float(hreg["potencia_nominal_conjunto_1"]) * availability
        )

    def test_ramp_branch_skips_unit_row_with_missing_date(self, tmp_path) -> None:
        """A unit row with a conjunto but a BLANK online date is skipped, not crashed.

        inewave parses ``conjunto_maquina_entrada`` and ``data_entrada_operacao``
        independently, so a malformed exph can carry a unit row that has a machine
        group set but a ``NaT`` online date. Filtering on the date (the defining
        field of a unit row) and skipping a ``NaN`` conjunto means that row never
        reaches ``filling_stage_id`` with a ``NaT`` (which would yield ``nan`` and
        raise ``TypeError`` in ``range(...)``). The remaining valid unit row still
        drives ``full_online_sid``, so JURUENA still emits its ramp rows.
        """
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        # JURUENA exph: schedule row + ONE malformed unit row (conjunto 1 set,
        # date NaT) ORDERED BEFORE the valid unit row (conjunto 1, Jan-2025 →
        # stage 4). The malformed row is placed first deliberately: the old
        # conjunto-based filter kept it, and its ``NaT`` → ``nan`` stage made the
        # running ``max(...)`` for ``full_online_sid`` collapse to ``nan`` (nan
        # comparisons are always False, so a leading nan is never displaced),
        # crashing ``range(...)`` with a TypeError. The date filter + NaN-conjunto
        # guard drop it so only the valid stage-4 row survives.
        expansoes = pd.DataFrame(
            {
                "codigo_usina": [309, 309, 309],
                "nome_usina": ["JURUENA", "JURUENA", "JURUENA"],
                "data_inicio_enchimento": [
                    pd.Timestamp("2024-10-01"),
                    pd.NaT,
                    pd.NaT,
                ],
                "duracao_enchimento": [1, 0, 0],
                "volume_morto": [0.0, 0.0, 0.0],
                "data_entrada_operacao": [
                    pd.Timestamp("2024-11-01"),
                    pd.NaT,  # malformed: conjunto set but no online date
                    pd.Timestamp("2025-01-01"),
                ],
                "conjunto_maquina_entrada": [pd.NA, 1, 1],
                "maquina_entrada": [pd.NA, 2, 1],
            }
        )
        exph = MagicMock()
        exph.expansoes = expansoes
        case = _hydro_case(
            tmp_path,
            cadastro=_make_ne_cadastro(),
            confhd=_make_ne_confhd_df(),
            dger=_make_hydro_dger_mock(
                start_year=2024, start_month=9, num_anos=3, num_anos_pos=0
            ),
            exph=exph,
        )
        id_map = _ne_filling_id_map()
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=_make_ne_cadastro(),
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={},
            ),
        ):
            # Must not raise TypeError from a NaT-derived nan range bound.
            tbl = convert_storage_bounds(case, id_map)
        assert tbl is not None
        df = tbl.to_pandas()
        jur = df[df["hydro_id"] == id_map.hydro_id(309)].sort_values("stage_id")
        # The single valid unit row (stage 4) still drives full_online_sid, so the
        # pre-operating window is [0, 4) → stages 0, 1, 2, 3, exactly as the
        # all-valid mock.
        assert list(jur["stage_id"]) == [0, 1, 2, 3]


class TestFillingRampOnShortenedHorizon:
    """JURUENA (two 200 MW machines in conjunto 1) fills from stage 1 on a Sep-2024
    deck of 28 study months and one post-study year; a 12-month study ends at
    stage 12 and has 24 stages. Its first machine enters at stage 4."""

    def _juruena(self, tmp_path, *, first: str, second: str) -> pd.DataFrame:
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        cadastro = _make_ne_cadastro()
        cadastro.loc[309, "maquinas_conjunto_1"] = 2
        exph = _make_ne_exph_mock(first_unit_entry=first)
        exph.expansoes.loc[2, "data_entrada_operacao"] = pd.Timestamp(second)
        case = _hydro_case(
            tmp_path,
            cadastro=cadastro,
            confhd=_make_ne_confhd_df(),
            dger=_make_hydro_dger_mock(
                start_year=2024, start_month=9, num_anos=3, num_anos_pos=1
            ),
            exph=exph,
        )
        case.__dict__["horizon"] = study_horizon(case.dger, study_months=12)
        id_map = _ne_filling_id_map()
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds.read_cadastro",
                return_value=cadastro,
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={},
            ),
        ):
            table = convert_storage_bounds(case, id_map)
        assert table is not None
        df = table.to_pandas()
        return df[df["hydro_id"] == id_map.hydro_id(309)].sort_values("stage_id")

    def test_the_machines_in_force_at_the_transition_hold_through_the_post_study(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.hydro import _reduced_caps

        # The second machine (Jul 2026, stage 22) never enters: from stage 4 the
        # plant keeps its one machine, not the two the registry declares.
        jur = self._juruena(tmp_path, first="2025-01-01", second="2026-07-01")

        hreg = _make_ne_cadastro().loc[309].copy()
        hreg["maquinas_conjunto_1"] = 2
        one_turbined, one_generation = _reduced_caps(hreg, {1: 1})
        assert one_generation < _reduced_caps(hreg, {1: 2})[1]
        assert list(jur.stage_id) == list(range(24))
        assert list(jur.max_generation_mw) == (
            [0.0] * 4 + [pytest.approx(one_generation)] * 20
        )
        assert list(jur.max_turbined_m3s) == (
            [0.0] * 4 + [pytest.approx(one_turbined)] * 20
        )

    def test_a_plant_with_every_machine_after_the_transition_never_generates(
        self, tmp_path
    ) -> None:
        jur = self._juruena(tmp_path, first="2026-05-01", second="2026-07-01")

        assert list(jur.stage_id) == list(range(24))
        assert list(jur.max_generation_mw) == [0.0] * 24
        assert list(jur.max_turbined_m3s) == [0.0] * 24


_FLOOR_CUT = "hydro-bounds-floor-above-machines-in-service"
_OUTFLOW_BEFORE_FILLING = "hydro-bounds-outflow-before-filling-dropped"


def _dated(kind: str, year: int, month: int, value: float) -> dict:
    """A dated MODIF.DAT temporal record as ``_extract_temporal_overrides`` yields
    it; a VMINT or VMAXT volume is in hm³."""
    return {
        "type": kind,
        "period": None,
        "year": year,
        "month": month,
        "value": value,
        "unit": "h",
    }


class TestFillingRampMerge:
    """A filling plant's ramp row and a modif.dat or ghmin.dat bound on the same
    (hydro, stage) merge into one row that keeps both.

    With the first unit entering Dec-2024 under the Sep-2024 horizon, JURUENA
    is before filling at stage 0, filling at stage 1, in operation with no
    machine at stage 2 and with one (222.2 m³/s, 200 MW) at stage 3; from stage
    4 both machines are in service and no ramp row is written.
    """

    def _case(self, tmp_path):
        case = _ne_filling_case(
            tmp_path, first_unit_entry="2024-12-01", modif=modif_mock()
        )
        case.files = dataclasses.replace(case.files, modif=tmp_path / "modif.dat")
        return case

    def _patches(self, overrides, ghmin):
        return (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._extract_temporal_overrides",
                return_value={309: list(overrides)},
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value={309: dict(ghmin)},
            ),
        )

    def _run(
        self,
        tmp_path,
        overrides: Sequence[dict] = (),
        ghmin: dict[int, float] | None = None,
    ) -> tuple[pd.DataFrame, list[dx.Diagnostic]]:
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        id_map = _ne_filling_id_map()
        overrides_patch, ghmin_patch = self._patches(overrides, ghmin or {})
        with dx.collect() as collected, overrides_patch, ghmin_patch:
            tbl = convert_storage_bounds(self._case(tmp_path), id_map)
        assert tbl is not None
        df = tbl.to_pandas()
        rows = df[df["hydro_id"] == id_map.hydro_id(309)].set_index("stage_id")
        assert rows.index.is_unique
        return rows, collected

    def test_deck_storage_and_outflow_survive_on_a_ramp_stage(self, tmp_path) -> None:
        rows, _ = self._run(
            tmp_path,
            [
                _dated("VMINT", 2024, 11, 1.0),
                _dated("VMAXT", 2024, 11, 2.5),
                _dated("VAZMINT", 2024, 10, 15.0),
            ],
        )
        stage = rows.loc[2]
        assert stage["min_storage_hm3"] == pytest.approx(1.0)
        assert stage["max_storage_hm3"] == pytest.approx(2.5)
        assert stage["min_outflow_m3s"] == pytest.approx(15.0)
        assert stage["max_turbined_m3s"] == 0.0
        assert stage["max_generation_mw"] == 0.0
        assert stage["min_generation_mw"] == 0.0
        assert rows.loc[1, "min_outflow_m3s"] == pytest.approx(15.0)

    def test_tighter_deck_ceiling_wins_over_the_machines_in_service(
        self, tmp_path
    ) -> None:
        rows, _ = self._run(
            tmp_path,
            [
                _dated("TURBMAXT", 2024, 11, 500.0),
                _dated("TURBMAXT", 2024, 12, 100.0),
            ],
        )
        assert rows.loc[2, "max_turbined_m3s"] == 0.0
        assert rows.loc[3, "max_turbined_m3s"] == pytest.approx(100.0)
        assert rows.loc[3, "max_generation_mw"] == pytest.approx(200.0)

    def test_deck_floor_above_the_machines_in_service_is_held_to_them(
        self, tmp_path
    ) -> None:
        rows, collected = self._run(
            tmp_path, [_dated("TURBMINT", 2024, 12, 300.0)], ghmin={3: 250.0}
        )
        assert rows.loc[3, "min_turbined_m3s"] == pytest.approx(222.2)
        assert rows.loc[3, "min_generation_mw"] == pytest.approx(200.0)
        assert rows.loc[4, "min_turbined_m3s"] == pytest.approx(300.0)
        (warning,) = [d for d in collected if d.code == _FLOOR_CUT]
        assert warning.severity is Severity.WARNING
        assert warning.table is not None
        assert warning.table.rows == [
            [309, "JURUENA", "Min turbined flow (m³/s)", "3", 300.0, 222.2],
            [309, "JURUENA", "Min generation (MW)", "3", 250.0, 200.0],
        ]

    def test_deck_floor_within_the_machines_in_service_is_kept(self, tmp_path) -> None:
        rows, collected = self._run(tmp_path, ghmin={3: 150.0})
        assert rows.loc[3, "min_generation_mw"] == pytest.approx(150.0)
        assert not [d for d in collected if d.code == _FLOOR_CUT]

    def test_ghmin_on_a_stage_without_machines_is_held_to_zero(self, tmp_path) -> None:
        rows, collected = self._run(tmp_path, ghmin={2: 123.0})
        assert rows.loc[2, "max_turbined_m3s"] == 0.0
        assert rows.loc[2, "max_generation_mw"] == 0.0
        assert rows.loc[2, "min_generation_mw"] == 0.0
        (warning,) = [d for d in collected if d.code == _FLOOR_CUT]
        assert warning.table is not None
        assert warning.table.rows == [
            [309, "JURUENA", "Min generation (MW)", "2", 123.0, 0.0]
        ]

    def test_minimum_outflow_before_filling_is_left_out_with_a_note(
        self, tmp_path
    ) -> None:
        rows, collected = self._run(tmp_path, [_dated("VAZMINT", 2024, 9, 15.0)])
        assert pd.isna(rows.loc[0, "min_outflow_m3s"])
        assert rows.loc[1, "min_outflow_m3s"] == pytest.approx(15.0)
        (note,) = [d for d in collected if d.code == _OUTFLOW_BEFORE_FILLING]
        assert note.severity is Severity.INFO
        assert note.table is not None
        assert note.table.rows == [[309, "JURUENA", "0", 15.0]]

    def test_ramp_without_deck_bounds_reports_nothing(self, tmp_path) -> None:
        _, collected = self._run(tmp_path)
        assert not [
            d for d in collected if d.code in (_FLOOR_CUT, _OUTFLOW_BEFORE_FILLING)
        ]

    def test_ceiling_stays_at_the_machines_in_service_after_the_clamp(
        self, tmp_path
    ) -> None:
        """A floor left above the machines in service would have the clamp raise
        the ramp ceiling to it, handing the plant machines it does not have yet."""
        from novomodelo_bridge.core.emission_checks import (
            clamp_hydro_bounds_to_declared,
        )
        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydros,
            convert_per_stage_capacity_caps,
            convert_storage_bounds,
        )
        from novomodelo_bridge.newave.pipeline import _fold_per_stage_capacity_caps

        case = self._case(tmp_path)
        id_map = _ne_filling_id_map()
        overrides_patch, ghmin_patch = self._patches(
            [_dated("TURBMINT", 2024, 12, 300.0)], {3: 250.0}
        )
        with dx.collect() as collected, overrides_patch, ghmin_patch:
            clamped = clamp_hydro_bounds_to_declared(
                convert_hydros(case, id_map),
                _fold_per_stage_capacity_caps(
                    convert_storage_bounds(case, id_map),
                    convert_per_stage_capacity_caps(case, id_map),
                ),
                source_codes={id_map.hydro_id(c): c for c in id_map.all_hydro_codes},
                raise_to_minimum=True,
            )
        assert clamped is not None
        df = clamped.to_pandas()
        stage = df[(df["hydro_id"] == id_map.hydro_id(309)) & (df["stage_id"] == 3)]
        assert stage["max_turbined_m3s"].tolist() == [pytest.approx(222.2)]
        assert stage["max_generation_mw"].tolist() == [pytest.approx(200.0)]
        assert "hydro-bounds-raised-to-declared-minimum" not in [
            d.code for d in collected
        ]


class TestFillingDeadVolumeCap:
    """JURUENA fills from stage 1 on a Sep-2024 deck of 28 study months and one
    post-study year; a 12-month study ends at stage 12 and has 24 stages."""

    def _run(
        self,
        tmp_path,
        *,
        duracao: int,
        study_months: int | None = None,
        post_study_months: int | None = None,
        filling_start: str | None = None,
        overrides: Sequence[dict] = (),
    ) -> pd.DataFrame:
        from novomodelo_bridge.newave.converters.hydro import convert_storage_bounds

        exph = _make_ne_exph_mock(duracao=duracao)
        if filling_start is not None:
            exph.expansoes.loc[0, "data_inicio_enchimento"] = pd.Timestamp(
                filling_start
            )
        case = _hydro_case(
            tmp_path,
            cadastro=_make_ne_cadastro(),
            confhd=_make_ne_confhd_df(),
            dger=_make_hydro_dger_mock(
                start_year=2024, start_month=9, num_anos=3, num_anos_pos=1
            ),
            exph=exph,
            modif=modif_mock(),
        )
        case.files = dataclasses.replace(case.files, modif=tmp_path / "modif.dat")
        if study_months is not None or post_study_months is not None:
            case.__dict__["horizon"] = study_horizon(
                case.dger,
                study_months=study_months,
                post_study_months=post_study_months,
            )
        with patch(
            "novomodelo_bridge.newave.converters.hydro.bounds._extract_temporal_overrides",
            return_value={309: list(overrides)},
        ):
            table = convert_storage_bounds(case, _ne_filling_id_map())
        assert table is not None
        return table.to_pandas()

    @pytest.mark.parametrize(
        "duracao", [11, 14], ids=["entering-at-the-transition", "entering-after-it"]
    )
    def test_in_progress_filling_is_capped_at_dead_volume_until_the_horizon_end(
        self, tmp_path, duracao: int
    ) -> None:
        df = self._run(tmp_path, duracao=duracao, study_months=12)

        held = df[df["filling_min_rate_m3s"].notna()]
        entry = 1 + duracao
        assert held["hydro_id"].tolist() == [_ne_filling_id_map().hydro_id(309)] * (
            24 - entry
        )
        assert held["stage_id"].tolist() == list(range(entry, 24))
        assert held["max_storage_hm3"].tolist() == [pytest.approx(2.93)] * (24 - entry)
        assert held["filling_min_rate_m3s"].tolist() == [0.0] * (24 - entry)
        assert list(df.columns)[-2:] == ["max_generation_mw", "filling_min_rate_m3s"]

    def test_entry_beyond_the_horizon_adds_no_column(self, tmp_path) -> None:
        df = self._run(tmp_path, duracao=30, study_months=12)

        assert "filling_min_rate_m3s" not in df.columns

    @pytest.mark.parametrize(
        ("duracao", "filling_start"),
        [(5, None), (3, "2025-09-01")],
        ids=["finished-before-the-transition", "not-started-at-the-transition"],
    )
    def test_filling_that_never_reaches_the_hold_adds_no_column(
        self, tmp_path, duracao: int, filling_start: str | None
    ) -> None:
        df = self._run(
            tmp_path, duracao=duracao, study_months=12, filling_start=filling_start
        )

        assert "filling_min_rate_m3s" not in df.columns

    def test_filling_not_started_at_the_transition_keeps_no_minimum_outflow(
        self, tmp_path
    ) -> None:
        with dx.collect() as collected:
            df = self._run(
                tmp_path,
                duracao=3,
                study_months=12,
                filling_start="2025-09-01",
                overrides=[_dated("VAZMINT", 2024, 10, 15.0)],
            )

        assert df["min_outflow_m3s"].isna().all()
        (note,) = [d for d in collected if d.code == _OUTFLOW_BEFORE_FILLING]
        assert note.table is not None
        assert note.table.rows == [[309, "JURUENA", "1-23", 15.0]]

    def test_filling_starting_after_the_deck_study_keeps_its_outflow_from_its_start(
        self, tmp_path
    ) -> None:
        with dx.collect() as collected:
            df = self._run(
                tmp_path,
                duracao=3,
                filling_start="2027-01-01",
                overrides=[_dated("VAZMINT", 2024, 10, 15.0)],
            )

        outflow = df.set_index("stage_id")["min_outflow_m3s"]
        assert outflow.loc[:27].isna().all()
        assert outflow.loc[28:].tolist() == [15.0] * 12
        (note,) = [d for d in collected if d.code == _OUTFLOW_BEFORE_FILLING]
        assert note.table is not None
        assert note.table.rows == [[309, "JURUENA", "1-27", 15.0]]

    def test_in_progress_filling_entering_in_the_added_months_is_held_at_dead_volume(
        self, tmp_path
    ) -> None:
        df = self._run(tmp_path, duracao=41, post_study_months=24)

        held = df[df["filling_min_rate_m3s"].notna()]
        assert held["hydro_id"].tolist() == [_ne_filling_id_map().hydro_id(309)] * 10
        assert held["stage_id"].tolist() == list(range(42, 52))
        assert held["max_storage_hm3"].tolist() == [pytest.approx(2.93)] * 10
        assert held["filling_min_rate_m3s"].tolist() == [0.0] * 10

    def test_filling_in_the_added_post_study_months_keeps_no_minimum_outflow(
        self, tmp_path
    ) -> None:
        with dx.collect() as collected:
            df = self._run(
                tmp_path,
                duracao=3,
                post_study_months=24,
                filling_start="2028-01-01",
                overrides=[_dated("VAZMINT", 2024, 10, 15.0)],
            )

        assert df["min_outflow_m3s"].isna().all()
        (note,) = [d for d in collected if d.code == _OUTFLOW_BEFORE_FILLING]
        assert note.table is not None
        assert note.table.rows == [[309, "JURUENA", "1-51", 15.0]]

    def test_merged_row_floor_is_held_to_the_cap(self, tmp_path) -> None:
        df = self._run(
            tmp_path,
            duracao=14,
            study_months=12,
            overrides=[
                _dated("VMINT", 2024, 12, 5.0),
                _dated("VAZMINT", 2024, 10, 15.0),
                _dated("TURBMINT", 2024, 10, 50.0),
            ],
        )

        stage = df[df["stage_id"] == 16].iloc[0]
        assert stage["min_storage_hm3"] == pytest.approx(2.93)
        assert stage["max_storage_hm3"] == pytest.approx(2.93)
        assert stage["filling_min_rate_m3s"] == 0.0
        assert stage["min_outflow_m3s"] == pytest.approx(15.0)
        assert stage["min_turbined_m3s"] == pytest.approx(50.0)
        assert not df.duplicated(["hydro_id", "stage_id"]).any()

    def test_full_horizon_schema_is_unchanged(self, tmp_path) -> None:
        df = self._run(tmp_path, duracao=14)

        assert list(df.columns) == [
            "hydro_id",
            "stage_id",
            "min_storage_hm3",
            "max_storage_hm3",
            "min_turbined_m3s",
            "max_turbined_m3s",
            "min_outflow_m3s",
            "min_generation_mw",
            "max_generation_mw",
        ]


class TestMergeHydroBoundsMaxGenColumn:
    """``_merge_hydro_bounds`` carries ``max_generation_mw``.

    The storage-side bounds table may include a ``max_generation_mw`` column
    (added for filling plants). The polars ``how="full"`` join in
    ``_merge_hydro_bounds`` must preserve that storage-only column in the
    merged result, since it has no counterpart on the withdrawal side.
    """

    def test_storage_side_max_generation_column_survives_full_join(self) -> None:
        """A storage-only max_generation_mw column appears in the merged table."""
        from novomodelo_bridge.newave.pipeline import _merge_hydro_bounds

        withdrawal = pa.table(
            {
                "hydro_id": pa.array([0, 1], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "water_withdrawal_m3s": pa.array([1.5, 2.5], type=pa.float64()),
            }
        )
        storage = pa.table(
            {
                "hydro_id": pa.array([0, 1], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "min_generation_mw": pa.array([10.0, 20.0], type=pa.float64()),
                "max_generation_mw": pa.array([100.0, None], type=pa.float64()),
            }
        )

        result = _merge_hydro_bounds(withdrawal, storage)

        assert result is not None
        assert "max_generation_mw" in result.column_names


# ---------------------------------------------------------------------------
# Helper builders for water-withdrawal tests.
# ---------------------------------------------------------------------------


def _make_dsvagua_df(rows: list[dict]) -> pd.DataFrame:
    """Build a synthetic dsvagua desvios DataFrame from explicit rows."""
    return pd.DataFrame(rows)


class TestWaterWithdrawalConversion:
    """Unit tests for ``convert_water_withdrawal`` in ``hydro.py``."""

    def _make_id_map(self) -> NewaveIdMap:
        """Two hydros: The source model codes 10 and 20 -> Novomodelo IDs 0 and 1."""
        return NewaveIdMap(
            subsystem_ids=[1],
            hydro_codes=[10, 20],
            thermal_codes=[],
        )

    def _withdrawal_case(self, tmp_path, *, dsvagua, dger, confhd=None):
        """Build a case for ``convert_water_withdrawal`` with dsvagua/dger/confhd
        mocks pre-cached (dsvagua path set so the present-file guard passes)."""
        parsed: dict = {"dger": dger, "dsvagua": dsvagua}
        if confhd is not None:
            parsed["confhd"] = confhd
        return make_case(
            make_nw_files(tmp_path, dsvagua=tmp_path / "dsvagua.dat"), **parsed
        )

    def test_basic_returns_correct_schema(self, tmp_path: Path) -> None:
        """Two plants, three dates each: table has the three expected columns."""
        import datetime

        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        rows = [
            {
                "codigo_usina": 10,
                "data": datetime.datetime(2020, 1, 1),
                "valor": -2.0,
            },
            {
                "codigo_usina": 10,
                "data": datetime.datetime(2020, 2, 1),
                "valor": -3.0,
            },
            {
                "codigo_usina": 20,
                "data": datetime.datetime(2020, 1, 1),
                "valor": -1.0,
            },
        ]
        dger_mock = _make_dger_mock(2020, 1, 5)

        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = _make_dsvagua_df(rows)
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = dger_mock.ano_inicio_estudo
        mock_dger.mes_inicio_estudo = dger_mock.mes_inicio_estudo
        mock_dger.num_anos_estudo = dger_mock.num_anos_estudo

        mock_confhd = MagicMock()
        mock_confhd.usinas = pd.DataFrame(
            columns=["codigo_usina", "codigo_usina_jusante", "nome_usina"]
        )
        case = self._withdrawal_case(
            tmp_path, dsvagua=mock_dsvagua, dger=mock_dger, confhd=mock_confhd
        )
        result = convert_water_withdrawal(case, self._make_id_map())

        assert result is not None
        assert result.schema.names == ["hydro_id", "stage_id", "water_withdrawal_m3s"]
        assert result.schema.field("hydro_id").type == pa.int32()
        assert result.schema.field("stage_id").type == pa.int32()
        assert result.schema.field("water_withdrawal_m3s").type == pa.float64()

    def test_sign_negation_and_stage_mapping(self, tmp_path: Path) -> None:
        """valor=-5.0 at 2020-02 -> water_withdrawal_m3s=5.0, stage_id=1."""
        import datetime

        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        (tmp_path / "dsvagua.dat").touch()
        (tmp_path / "dger.dat").touch()

        rows = [
            {"codigo_usina": 10, "data": datetime.datetime(2020, 2, 1), "valor": -5.0}
        ]
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = _make_dsvagua_df(rows)
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2020
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 5
        mock_dger.num_anos_pos_estudo = 0

        mock_confhd = MagicMock()
        mock_confhd.usinas = pd.DataFrame(
            columns=["codigo_usina", "codigo_usina_jusante", "nome_usina"]
        )
        case = self._withdrawal_case(
            tmp_path, dsvagua=mock_dsvagua, dger=mock_dger, confhd=mock_confhd
        )
        result = convert_water_withdrawal(case, id_map)

        assert result is not None
        assert result.num_rows == 1
        row = result.to_pydict()
        assert row["hydro_id"][0] == id_map.hydro_id(10)
        assert row["stage_id"][0] == 1
        assert row["water_withdrawal_m3s"][0] == pytest.approx(5.0)

    def test_groupby_sum_same_plant_same_date(self, tmp_path: Path) -> None:
        """Two rows with the same plant/date are summed then negated."""
        import datetime

        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        (tmp_path / "dsvagua.dat").touch()
        (tmp_path / "dger.dat").touch()

        rows = [
            {"codigo_usina": 10, "data": datetime.datetime(2020, 1, 1), "valor": -3.0},
            {"codigo_usina": 10, "data": datetime.datetime(2020, 1, 1), "valor": -7.0},
        ]
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = _make_dsvagua_df(rows)
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2020
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 5
        mock_dger.num_anos_pos_estudo = 0

        mock_confhd = MagicMock()
        mock_confhd.usinas = pd.DataFrame(
            columns=["codigo_usina", "codigo_usina_jusante", "nome_usina"]
        )
        case = self._withdrawal_case(
            tmp_path, dsvagua=mock_dsvagua, dger=mock_dger, confhd=mock_confhd
        )
        result = convert_water_withdrawal(case, id_map)

        assert result is not None
        assert result.num_rows == 1
        row = result.to_pydict()
        # -3.0 + -7.0 = -10.0; negated -> 10.0
        assert row["water_withdrawal_m3s"][0] == pytest.approx(10.0)
        assert row["stage_id"][0] == 0

    def test_missing_dsvagua_file_returns_none(self, tmp_path: Path) -> None:
        """When dsvagua.dat is absent the converter returns None without error."""
        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        # dsvagua absent (path None) — the converter must return None before
        # touching dger.
        case = make_case(make_nw_files(tmp_path, dsvagua=None))
        result = convert_water_withdrawal(case, self._make_id_map())
        assert result is None

    def test_empty_desvios_returns_none(self, tmp_path: Path) -> None:
        """When desvios is None the converter returns None."""
        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = None
        mock_dger = MagicMock()
        mock_dger.outros_usos_da_agua = 1
        mock_dger.ano_inicio_estudo = 2020
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 5

        case = self._withdrawal_case(tmp_path, dsvagua=mock_dsvagua, dger=mock_dger)
        result = convert_water_withdrawal(case, self._make_id_map())

        assert result is None

    def test_dger_outros_usos_da_agua_zero_skips_dsvagua(self, tmp_path: Path) -> None:
        """``dger.outros_usos_da_agua == 0`` short-circuits the conversion.

        Mirrors the source model's own behaviour — when the dger switch is 0 the solver
        ignores ``dsvagua.dat`` regardless of its content, so the converter must not
        emit any water-withdrawal rows.
        """
        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        mock_dger = MagicMock()
        mock_dger.outros_usos_da_agua = 0
        mock_dger.ano_inicio_estudo = 2020
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 5

        # Do NOT pre-cache the dsvagua slot: the dger switch must short-circuit
        # before ``case.dsvagua`` is ever accessed. If the short-circuit
        # regressed, the cached_property would attempt to parse the (absent)
        # dsvagua.dat path and raise, failing this test loudly.
        case = make_case(
            make_nw_files(tmp_path, dsvagua=tmp_path / "dsvagua.dat"),
            dger=mock_dger,
        )
        result = convert_water_withdrawal(case, self._make_id_map())

        assert result is None
        # The short-circuit must happen before any dsvagua access.
        assert "dsvagua" not in case.__dict__

    def test_codes_outside_id_map_are_dropped(self, tmp_path: Path) -> None:
        """``codigo_usina`` codes the id_map doesn't know are silently dropped.

        ``dsvagua.dat`` frequently carries codes for non-dispatchable
        plants (fictitious nodes, RHEs, etc.) that are filtered out of
        the id_map; logging a warning for each would be noisy.
        """
        import datetime

        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        (tmp_path / "dsvagua.dat").touch()
        (tmp_path / "dger.dat").touch()

        rows = [
            {"codigo_usina": 10, "data": datetime.datetime(2020, 1, 1), "valor": -4.0},
            {"codigo_usina": 99, "data": datetime.datetime(2020, 1, 1), "valor": -2.0},
        ]
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[10], thermal_codes=[])

        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = _make_dsvagua_df(rows)
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2020
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 5
        mock_dger.num_anos_pos_estudo = 0

        mock_confhd = MagicMock()
        mock_confhd.usinas = pd.DataFrame(
            columns=["codigo_usina", "codigo_usina_jusante", "nome_usina"]
        )
        case = self._withdrawal_case(
            tmp_path, dsvagua=mock_dsvagua, dger=mock_dger, confhd=mock_confhd
        )
        result = convert_water_withdrawal(case, id_map)

        assert result is not None
        assert result.num_rows == 1
        row = result.to_pydict()
        assert row["water_withdrawal_m3s"][0] == pytest.approx(4.0)

    def _three_year_deck(self, tmp_path: Path, *, study_months: int | None = None):
        """A January 2024 deck of 3 study years and 1 post-study year in which
        plant 10 withdraws ``s`` m3/s at every deck study stage ``s``, and the
        withdrawal table converted at *study_months* study stages."""
        import datetime

        from novomodelo_bridge.newave.converters.hydro import convert_water_withdrawal

        dger = _make_hydro_dger_mock(
            start_year=2024, start_month=1, num_anos=3, num_anos_pos=1
        )
        deck = study_horizon(dger)
        rows = [
            {
                "codigo_usina": 10,
                "data": datetime.datetime(*deck.year_month(s), 1),
                "valor": -float(s),
            }
            for s in range(deck.study_months)
        ]
        mock_dsvagua = MagicMock()
        mock_dsvagua.desvios = _make_dsvagua_df(rows)
        mock_confhd = MagicMock()
        mock_confhd.usinas = pd.DataFrame(
            columns=["codigo_usina", "codigo_usina_jusante", "nome_usina"]
        )
        case = self._withdrawal_case(
            tmp_path, dsvagua=mock_dsvagua, dger=dger, confhd=mock_confhd
        )
        case.study_months = study_months
        table = convert_water_withdrawal(case, self._make_id_map())
        assert table is not None
        by_stage = dict(
            zip(
                table["stage_id"].to_pylist(),
                table["water_withdrawal_m3s"].to_pylist(),
                strict=True,
            )
        )
        return case.horizon, by_stage

    @pytest.mark.parametrize(
        ("study_months", "first_post_study"), [(18, 6.0), (35, 23.0)]
    )
    def test_shortened_post_study_repeats_the_window(
        self, tmp_path: Path, study_months: int, first_post_study: float
    ) -> None:
        """The post-study repeats the 12 stages before the transition, month by
        month, not the last calendar year the plant lists (which a transition
        in July cuts to January-June, and one in December to January-November)."""
        horizon, by_stage = self._three_year_deck(tmp_path, study_months=study_months)

        assert by_stage[study_months] == first_post_study
        for stage in range(study_months, horizon.total_stages):
            assert by_stage[stage] == horizon.post_study_source_stage(
                stage, seasonalize=True
            )
        assert sorted(by_stage) == list(range(horizon.total_stages))

    def test_full_horizon_repeats_the_last_year(self, tmp_path: Path) -> None:
        horizon, by_stage = self._three_year_deck(tmp_path)

        assert horizon.total_stages == 48
        assert [by_stage[36 + k] for k in range(12)] == [24.0 + k for k in range(12)]


class TestOutageRateOvershoots:
    """TEIF and IP above 100% clamp to 100%, reported in one table per run."""

    def test_rates_clamp_into_zero_to_one_hundred(self) -> None:
        from novomodelo_bridge.newave.converters.hydro.bounds import _clamp_outage_pct

        assert _clamp_outage_pct(50.0) == 50.0
        assert _clamp_outage_pct(150.0) == 100.0
        assert _clamp_outage_pct(-1.0) == 0.0
        assert _clamp_outage_pct(float("nan")) == 0.0

    def test_overshoots_fold_into_one_table(self) -> None:
        from novomodelo_bridge.newave.converters.hydro.bounds import (
            _report_outage_overshoots,
        )

        cadastro = _head_corrected_two_plant_cadastro()
        cadastro.loc[1, "teif"] = 150.0
        cadastro.loc[1, "ip"] = 200.0
        cadastro.loc[2, "teif"] = 120.0

        with dx.collect() as collected:
            _report_outage_overshoots(cadastro, [1, 2])

        [diag] = collected
        assert diag.code == "hydro-outage-rate-clamped"
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [1, "USINA_A", "TEIF", 150.0],
            [1, "USINA_A", "IP", 200.0],
            [2, "USINA_B", "TEIF", 120.0],
        ]
        assert_no_repo_internal_leaks(collected)

    def test_rates_within_range_report_nothing(self) -> None:
        from novomodelo_bridge.newave.converters.hydro.bounds import (
            _report_outage_overshoots,
        )

        with dx.collect() as collected:
            _report_outage_overshoots(_head_corrected_two_plant_cadastro(), [1, 2])

        assert collected == []

    def test_clamped_rate_leaves_no_available_capacity(self) -> None:
        from novomodelo_bridge.newave.converters.hydro.bounds import _operational_caps

        cadastro = _head_corrected_two_plant_cadastro()
        cadastro.loc[1, "teif"] = 150.0

        assert _operational_caps(cadastro.loc[1]) == (0.0, 0.0)


class TestExpansionRampBounds:
    """An ``EE`` plant's capacity follows the machines in service, and the
    folded ``hydro_bounds`` carries it on the same ``(hydro, stage)`` row as any
    MODIF/GHMIN bound — never as a competing row."""

    # Both plants carry a VMINT from Mar-2024 (stage 2), inside plant 2's ramp.
    _VMINT = [
        {
            "type": "VMINT",
            "period": None,
            "year": 2024,
            "month": 3,
            "value": 60.0,
            "unit": "h",
        }
    ]

    def _id_map(self) -> NewaveIdMap:
        return NewaveIdMap(subsystem_ids=[1], hydro_codes=[1, 2], thermal_codes=[])

    def _run(
        self,
        tmp_path,
        *,
        plant_2: Sequence[dict] = (),
        ghmin: dict[int, dict[int, float]] | None = None,
    ) -> pd.DataFrame:
        from novomodelo_bridge.newave.converters.hydro import (
            convert_per_stage_capacity_caps,
            convert_storage_bounds,
        )
        from novomodelo_bridge.newave.pipeline import _fold_per_stage_capacity_caps

        case = _ee_expansion_case(tmp_path, modif=modif_mock())
        case.files = dataclasses.replace(case.files, modif=tmp_path / "modif.dat")
        with (
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._extract_temporal_overrides",
                return_value={1: self._VMINT, 2: [*self._VMINT, *plant_2]},
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.bounds._read_ghmin_per_stage",
                return_value=ghmin or {},
            ),
        ):
            tbl = _fold_per_stage_capacity_caps(
                convert_storage_bounds(case, self._id_map()),
                convert_per_stage_capacity_caps(case, self._id_map()),
            )
        assert tbl is not None
        return tbl.to_pandas()

    def test_generation_cap_follows_the_machines_in_service(self, tmp_path) -> None:
        # Jul-2024 entry under a Jan-2024 horizon is stage 6, so stages 0-5 carry
        # conjunto 1 alone (3 x 150 = 450 MW) and stage 6 onward the full 690 MW.
        plant = self._run(tmp_path).query("hydro_id == 1")
        assert list(plant.stage_id) == list(range(12))
        assert list(plant.max_generation_mw) == (
            [pytest.approx(450.0)] * 6 + [pytest.approx(690.0)] * 6
        )

    @pytest.mark.parametrize(
        ("entries", "profile"),
        [
            (("2024-07-01", "2026-03-01"), [450.0] * 6 + [570.0] * 30),
            (("2026-03-01", "2026-03-01"), [450.0] * 36),
        ],
        ids=["one-machine-after-the-transition", "every-machine-after-it"],
    )
    def test_shortened_study_holds_the_machines_in_force_at_the_transition(
        self, tmp_path, entries: tuple[str, str], profile: list[float]
    ) -> None:
        # A 24-month study of a 36-month deck: the Mar-2026 machine (stage 26)
        # never enters, and the post-study keeps what stage 23 has.
        from novomodelo_bridge.newave.converters.hydro import (
            convert_per_stage_capacity_caps,
        )

        case = _ee_expansion_case(
            tmp_path, dger=_make_hydro_dger_mock(num_anos=3, num_anos_pos=1)
        )
        case.exph.expansoes["data_entrada_operacao"] = [
            pd.Timestamp(entry) for entry in entries
        ]
        case.__dict__["horizon"] = study_horizon(case.dger, study_months=24)

        table = convert_per_stage_capacity_caps(case, self._id_map())

        assert table is not None
        plant = table.to_pandas().query("hydro_id == 1")
        assert list(plant.stage_id) == list(range(36))
        assert list(plant.max_generation_mw) == [pytest.approx(v) for v in profile]

    def test_non_expanding_plant_gets_its_available_power(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.hydro import _operational_caps

        hreg = _ee_expansion_case(tmp_path).hidr.cadastro.loc[1]
        other = self._run(tmp_path).query("hydro_id == 0")
        assert list(other.stage_id) == list(range(12))
        assert (
            list(other.max_generation_mw)
            == [pytest.approx(_operational_caps(hreg)[1])] * 12
        )

    def test_ramp_cap_and_modif_bound_share_one_row(self, tmp_path) -> None:
        df = self._run(tmp_path)
        assert not df.duplicated(subset=["hydro_id", "stage_id"]).any()
        row = df[(df.hydro_id == 1) & (df.stage_id == 2)].iloc[0]
        assert row.min_storage_hm3 == pytest.approx(60.0)
        assert row.max_generation_mw == pytest.approx(450.0)

    def test_ghmin_above_the_machines_in_service_is_held_to_them(
        self, tmp_path
    ) -> None:
        # Conjunto 1 alone is in service at stage 2: 3 x 150 = 450 MW.
        with dx.collect() as collected:
            df = self._run(tmp_path, ghmin={2: {2: 500.0}})
        row = df[(df.hydro_id == 1) & (df.stage_id == 2)].iloc[0]
        assert row.min_generation_mw == pytest.approx(450.0)
        assert row.max_generation_mw == pytest.approx(450.0)
        (warning,) = [d for d in collected if d.code == _FLOOR_CUT]
        assert warning.table is not None
        assert warning.table.rows == [
            [2, "USINA_B", "Min generation (MW)", "2", 500.0, 450.0]
        ]

    def test_looser_turbmaxt_yields_to_the_machines_in_service(self, tmp_path) -> None:
        # Conjunto 1 alone turbines 3 x 176.5 = 529.5 m³/s through stage 5; the
        # TURBMAXT binds once all machines are in, from stage 6.
        df = self._run(tmp_path, plant_2=[_dated("TURBMAXT", 2024, 3, 700.0)])
        plant = df.query("hydro_id == 1").set_index("stage_id")
        assert plant.loc[2:5, "max_turbined_m3s"].tolist() == [pytest.approx(529.5)] * 4
        assert (
            plant.loc[6:11, "max_turbined_m3s"].tolist() == [pytest.approx(700.0)] * 6
        )

    def test_ramp_turbined_cap_is_rated_at_the_declared_head(self, tmp_path) -> None:
        # Before the entry the cap equals what the plant declares with the
        # entering machines absent, and from it on what it declares with them:
        # the same head path as the declaration, so the ramp neither diverges
        # from it nor inflates it.
        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydros,
            convert_per_stage_capacity_caps,
        )

        cadastro = _head_corrected_two_plant_cadastro()
        cadastro.loc[2, "numero_conjuntos_maquinas"] = 2
        cadastro.loc[2, "maquinas_conjunto_2"] = 2
        cadastro.loc[2, "potencia_nominal_conjunto_2"] = 500.0
        cadastro.loc[2, "vazao_nominal_conjunto_2"] = 50.0
        cadastro.loc[2, "queda_nominal_conjunto_2"] = 200.0
        start_only = cadastro.copy()
        start_only.loc[2, "maquinas_conjunto_2"] = 0

        def declared_turbined(case) -> float:
            hydros = convert_hydros(case, self._id_map())["hydros"]
            return next(h for h in hydros if h["id"] == 1)["generation"][
                "max_turbined_m3s"
            ]

        ee_case = _ee_expansion_case(tmp_path, cadastro=cadastro)
        table = convert_per_stage_capacity_caps(ee_case, self._id_map())
        assert table is not None
        ramp = table.to_pandas().query("hydro_id == 1")
        start_cap = declared_turbined(_hydro_case(tmp_path, cadastro=start_only))
        final_cap = declared_turbined(_hydro_case(tmp_path, cadastro=cadastro))
        assert len(ramp) > 6
        assert list(ramp.max_turbined_m3s) == [pytest.approx(start_cap)] * 6 + [
            pytest.approx(final_cap)
        ] * (len(ramp) - 6)
        assert declared_turbined(ee_case) == pytest.approx(final_cap)


class TestTurbineLimitDataMissing:
    """A plant whose engolimento lacks a ``hidr.dat`` datum warns once, with
    the stages its cap was computed without it."""

    def _gap_rows(
        self, tmp_path: Path, cadastro: pd.DataFrame
    ) -> Sequence[Sequence[object]]:
        from novomodelo_bridge.newave.converters.hydro import (
            convert_per_stage_capacity_caps,
        )

        case = _hydro_case(
            tmp_path,
            cadastro=cadastro,
            confhd=_make_confhd_df(),
            rees=_make_ree_df(),
            dger=_make_hydro_dger_mock(
                start_year=2025, start_month=1, num_anos=1, num_anos_pos=0
            ),
        )
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[1, 2], thermal_codes=[])
        with dx.collect() as collected:
            convert_per_stage_capacity_caps(case, id_map)
        gaps = [d for d in collected if d.code == "turbine-limit-data-missing"]
        assert_no_repo_internal_leaks(gaps)
        if not gaps:
            return []
        (diagnostic,) = gaps
        assert diagnostic.table is not None
        return diagnostic.table.rows

    def test_complete_head_data_emits_no_warning(self, tmp_path: Path) -> None:
        assert self._gap_rows(tmp_path, _head_corrected_two_plant_cadastro()) == []

    def test_missing_rated_head_columns_warn_on_every_stage(
        self, tmp_path: Path
    ) -> None:
        cadastro = _head_corrected_two_plant_cadastro().drop(
            columns=[f"queda_nominal_conjunto_{i}" for i in range(1, 6)]
        )
        assert self._gap_rows(tmp_path, cadastro) == [
            [
                code,
                name,
                "queda_nominal_conjunto_*",
                "rated flow × availability",
                "0-11",
            ]
            for code, name in ((1, "USINA_A"), (2, "USINA_B"))
        ]

    def test_missing_specific_productivity_is_named(self, tmp_path: Path) -> None:
        cadastro = _head_corrected_two_plant_cadastro()
        cadastro.loc[2, "produtibilidade_especifica"] = 0.0
        assert self._gap_rows(tmp_path, cadastro) == [
            [
                2,
                "USINA_B",
                "produtibilidade_especifica",
                "rated flow × availability",
                "0-11",
            ]
        ]

    def test_set_with_machines_and_no_rated_head_is_named(self, tmp_path: Path) -> None:
        cadastro = _head_corrected_two_plant_cadastro()
        cadastro.loc[1, "numero_conjuntos_maquinas"] = 2
        cadastro.loc[1, "maquinas_conjunto_2"] = 2
        cadastro.loc[1, "potencia_nominal_conjunto_2"] = 500.0
        cadastro.loc[1, "vazao_nominal_conjunto_2"] = 50.0
        assert self._gap_rows(tmp_path, cadastro) == [
            [
                1,
                "USINA_A",
                "queda_nominal_conjunto_2",
                "rated flow of those sets, not head-corrected",
                "0-11",
            ]
        ]
