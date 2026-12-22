"""Unit tests for the source model hydro productivity converter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.newave.horizon import StudyHorizon, study_horizon
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files, modif_mock
from tests.newave.conftest import (
    _make_cfuga_rec,
    _make_confhd_df,
    _make_hidr_cadastro,
    _make_prod_model_dger_mock,
    assert_no_repo_internal_leaks,
)

if TYPE_CHECKING:
    from collections.abc import Collection

    from inewave.newave import Dger

# ---------------------------------------------------------------------------
# _per_stage_productivities: sazonaliza_cfuga_cmont behaviour
# ---------------------------------------------------------------------------


class TestPerStageProductivitiesSazonalCfugaCmont:
    """CFUGA/CMONT records are a step function over the study period.

    The source model's Dger ``sazonaliza_cfuga_cmont`` flag governs only the
    static post-study period: when ``1`` it repeats the last study year's
    levels month by month, when ``0`` it holds the last study stage's level.
    """

    def _hreg(self) -> pd.Series:
        # Linear cota polynomial so we can read head off the coefficients.
        return _make_hreg(
            {
                "tipo_regulacao": "M",
                "volume_minimo": 0.0,
                "volume_maximo": 1000.0,
                "a0_volume_cota": 0.0,
                "a1_volume_cota": 1.0,
                "a2_volume_cota": 0.0,
                "a3_volume_cota": 0.0,
                "a4_volume_cota": 0.0,
                "canal_fuga_medio": 0.0,
                "tipo_perda": 1,
                "perdas": 0.0,
                "produtibilidade_especifica": 1.0,
                "volume_referencia": 500.0,
            }
        )

    def _dger_case(self, tmp_path, sazonaliza: int, num_anos_estudo: int = 3):
        """Build a case whose ``dger`` carries a controllable
        ``sazonaliza_cfuga_cmont``.

        ``num_anos_estudo`` defaults to 3 → study_months = 4 + 2*12 = 28 (start
        month 9), placing the seasonal-cycle assertions inside the study period.
        Lower it to push the post-study freeze boundary earlier.
        """
        mock_dger = MagicMock()
        mock_dger.ano_inicio_estudo = 2024
        mock_dger.mes_inicio_estudo = 9
        mock_dger.num_anos_estudo = num_anos_estudo
        mock_dger.sazonaliza_cfuga_cmont = sazonaliza
        return make_case(tmp_path, dger=mock_dger)

    def test_step_function_carries_when_sazonaliza_zero(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.hydro import _per_stage_productivities

        overrides = [
            {"type": "CFUGA", "year": 2024, "month": 9, "value": 5.0},
            {"type": "CFUGA", "year": 2024, "month": 10, "value": 10.0},
        ]
        vals = _per_stage_productivities(
            self._hreg(),
            base_productivity=0.0,
            drop_overrides=overrides,
            case=self._dger_case(tmp_path, sazonaliza=0),
            total_stages=24,
        )

        # tipo_regulacao = "M": v_65 = vmin + 0.65*(vmax-vmin) = 650.
        # cota(650) = 0 + 1*650 = 650. perdas=0 → prod = 1 * (650 - cfuga).
        # Stage 0 = Sep 2024 → CFUGA 5.0 → 645.
        # Stage 1 = Oct 2024 → CFUGA 10.0 → 640.
        # Stage 12 = Sep 2025 → no event → step-function carries 10.0 →
        # head = 640 (step function, NOT seasonal).
        assert vals[0] == pytest.approx(645.0)
        assert vals[1] == pytest.approx(640.0)
        assert vals[12] == pytest.approx(640.0)

    def test_study_period_holds_the_last_record_when_sazonaliza_one(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.hydro import _per_stage_productivities

        overrides = [
            {"type": "CFUGA", "year": 2024, "month": 9, "value": 5.0},
            {"type": "CFUGA", "year": 2024, "month": 10, "value": 10.0},
        ]
        vals = _per_stage_productivities(
            self._hreg(),
            base_productivity=0.0,
            drop_overrides=overrides,
            case=self._dger_case(tmp_path, sazonaliza=1),
            total_stages=28,
        )

        # prod = 650 - cfuga (see test_step_function_carries_when_sazonaliza_zero).
        # Stage 12 = Sep 2025 is in the study, so the Oct 2024 level holds.
        assert vals[0] == pytest.approx(645.0)
        assert vals[1] == pytest.approx(640.0)
        assert vals[12] == pytest.approx(640.0)
        assert vals[24] == pytest.approx(640.0)

    def test_post_study_repeats_the_last_study_year_not_earlier_months(
        self, tmp_path
    ) -> None:
        """Months declared only in an early year never return.

        The record pattern of Tucurui (275) in a real deck: Sep-Nov of the
        first year, then Jan-Jul of each later year. The source model's
        post-study pattern holds the last study year's levels, so Sep and Oct
        stay at Jul's 5.45 m in that year and after it.
        """
        from novomodelo_bridge.newave.converters.hydro import _per_stage_productivities

        first_year = [(2024, 9, 5.0), (2024, 10, 4.9), (2024, 11, 5.45)]
        yearly = [7.34, 9.15, 10.86, 11.49, 9.99, 6.87, 5.45]
        later_years = [
            (year, month, value)
            for year in (2025, 2026)
            for month, value in enumerate(yearly, start=1)
        ]
        overrides = [
            {"type": "CFUGA", "year": year, "month": month, "value": value}
            for year, month, value in first_year + later_years
        ]
        vals = _per_stage_productivities(
            self._hreg(),
            base_productivity=0.0,
            drop_overrides=overrides,
            case=self._dger_case(tmp_path, sazonaliza=1),
            total_stages=28 + 12,
        )

        # Study = Sep 2024..Dec 2026 (stages 0-27); post-study from stage 28.
        assert vals[24] == pytest.approx(650.0 - 5.45)  # Sep 2026
        assert vals[25] == pytest.approx(650.0 - 5.45)  # Oct 2026
        assert vals[28] == pytest.approx(650.0 - 7.34)  # Jan, post-study
        assert vals[34] == pytest.approx(650.0 - 5.45)  # Jul, post-study
        assert vals[36] == pytest.approx(650.0 - 5.45)  # Sep, post-study
        assert vals[37] == pytest.approx(650.0 - 5.45)  # Oct, post-study

    def test_no_overrides_returns_base(self, tmp_path) -> None:
        """Without any CFUGA/CMONT overrides the base value is returned
        unchanged at every stage."""
        from novomodelo_bridge.newave.converters.hydro import _per_stage_productivities

        vals = _per_stage_productivities(
            self._hreg(),
            base_productivity=42.0,
            drop_overrides=[],
            case=make_case(tmp_path),
            total_stages=12,
        )
        assert vals == [42.0] * 12

    def test_post_study_continues_seasonal_cycle(self, tmp_path) -> None:
        """With ``sazonaliza_cfuga_cmont == 1`` post-study cycles, not freezes.

        With study_months = 4 (Sep-Dec 2024), stages 4+ are post-study and
        repeat the study's Sep=645 / Oct=640 rather than holding Dec's 640.
        """
        from novomodelo_bridge.newave.converters.hydro import _per_stage_productivities

        overrides = [
            {"type": "CFUGA", "year": 2024, "month": 9, "value": 5.0},
            {"type": "CFUGA", "year": 2024, "month": 10, "value": 10.0},
        ]
        vals = _per_stage_productivities(
            self._hreg(),
            base_productivity=0.0,
            drop_overrides=overrides,
            case=self._dger_case(tmp_path, sazonaliza=1, num_anos_estudo=1),
            total_stages=24,
        )

        # Post-study Sep (stage 12) keeps the seasonal Sep value (645), and
        # post-study Oct (stage 13) keeps Oct (640) — NOT frozen at Dec's 640.
        assert vals[12] == pytest.approx(645.0)
        assert vals[13] == pytest.approx(640.0)


def _make_hreg(overrides: dict) -> pd.Series:
    """Build a minimal plant cadastro row (pd.Series) for unit tests.

    Provides sensible defaults for all columns consumed by
    ``compute_productivity``.  Pass ``overrides`` to customise
    individual fields.
    """
    defaults: dict = {
        "nome_usina": "TEST",
        "produtibilidade_especifica": 0.009,
        "volume_minimo": 100.0,
        "volume_maximo": 1000.0,
        "volume_referencia": 500.0,
        "canal_fuga_medio": 250.0,
        "tipo_regulacao": "M",
        "tipo_perda": 1,
        "perdas": 5.0,  # percentage — divided by 100 in compute_productivity
        "a0_volume_cota": 300.0,
        "a1_volume_cota": 0.1,
        "a2_volume_cota": 0.0,
        "a3_volume_cota": 0.0,
        "a4_volume_cota": 0.0,
    }
    defaults.update(overrides)
    return pd.Series(defaults)


# ---------------------------------------------------------------------------
# convert_production_models unit tests
# ---------------------------------------------------------------------------


def _make_cmont_rec(month: int, year: int, nivel: float) -> MagicMock:
    import datetime

    r = MagicMock()
    type(r).__name__ = "CMONT"
    r.data_inicio = datetime.datetime(year, month, 1)
    r.nivel = nivel
    return r


class TestProductivitySinMeans:
    """SIN-mean productivity aggregation over synthetic plant sets.

    These exercise the EX / FICT / out-of-cadastro filtering and the averaging
    wiring of the ``PROD_MEDIA_SIN`` helpers without depending on the
    (git-ignored) example case. Every expected value is *derived* from the same
    synthetic cadastro the function reads — never a hard-coded example snapshot.
    The per-plant productivity math itself is covered by
    :class:`TestEquivalentProductivity` / :class:`TestComputeProductivity`.
    """

    @staticmethod
    def _cadastro(rows: dict[int, dict]) -> pd.DataFrame:
        """Build a ``Hidr.cadastro``-shaped frame indexed by plant code."""
        return pd.DataFrame({code: _make_hreg(ov) for code, ov in rows.items()}).T

    @staticmethod
    def _confhd(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def _case(
        self,
        tmp_path,
        cadastro: pd.DataFrame,
        confhd: pd.DataFrame,
        horizon: StudyHorizon | None = None,
        overrides_target: str = (
            "novomodelo_bridge.newave.converters.hydro.productivity._apply_permanent_overrides"
        ),
    ):
        """Build a case with hidr/confhd mocks. The ``_apply_permanent_overrides``
        identity patch, applied at *overrides_target* (the module that calls it),
        is returned separately so callers can ``with`` on it."""
        hidr_obj = MagicMock()
        hidr_obj.cadastro = cadastro
        confhd_obj = MagicMock()
        confhd_obj.usinas = confhd
        parsed = {} if horizon is None else {"horizon": horizon}
        case = make_case(tmp_path, hidr=hidr_obj, confhd=confhd_obj, **parsed)
        overrides = patch(overrides_target, new=lambda cadastro, case: cadastro)
        return case, overrides

    def test_prodt_sin_mean_averages_existing_nonfict_in_cadastro(
        self, tmp_path: Path
    ) -> None:
        """Mean over EX, non-FICT plants present in cadastro; others excluded."""
        from novomodelo_bridge.core.productivity import equivalent_productivity
        from novomodelo_bridge.newave.converters.hydro import compute_prodt_sin_mean

        cadastro = self._cadastro(
            {
                1: {"produtibilidade_especifica": 0.009, "canal_fuga_medio": 250.0},
                2: {"produtibilidade_especifica": 0.010, "canal_fuga_medio": 300.0},
                # code 3: ρ=0 sharing plant 1's posto → fictitious → excluded
                3: {"produtibilidade_especifica": 0.0},
                # code 4 is EX/non-fict but absent from cadastro → skipped
            }
        )
        confhd = self._confhd(
            [
                {
                    "codigo_usina": 1,
                    "nome_usina": "PLANT A",
                    "posto": 1,
                    "usina_existente": "EX",
                },
                {
                    "codigo_usina": 2,
                    "nome_usina": "PLANT B",
                    "posto": 2,
                    "usina_existente": "EX",
                },
                {
                    "codigo_usina": 3,
                    "nome_usina": "FICT TWIN",
                    "posto": 1,
                    "usina_existente": "EX",
                },
                {
                    "codigo_usina": 4,
                    "nome_usina": "PLANT D",
                    "posto": 4,
                    "usina_existente": "EX",
                },
                {
                    "codigo_usina": 5,
                    "nome_usina": "PLANT E",
                    "posto": 5,
                    "usina_existente": "NE",
                },
            ]
        )
        case, overrides = self._case(tmp_path, cadastro, confhd)
        with overrides:
            result = compute_prodt_sin_mean(case)

        expected = (
            equivalent_productivity(cadastro.loc[1])
            + equivalent_productivity(cadastro.loc[2])
        ) / 2
        assert result == pytest.approx(expected)

    def test_prodt_sin_mean_no_eligible_plants_returns_unit_fallback(
        self, tmp_path: Path
    ) -> None:
        """No EX/non-FICT plant in cadastro → fall back to 1.0, not divide-by-zero."""
        from novomodelo_bridge.newave.converters.hydro import compute_prodt_sin_mean

        cadastro = self._cadastro({1: {}})
        confhd = self._confhd(
            [
                {
                    "codigo_usina": 9,
                    "nome_usina": "FICT. ONLY",
                    "usina_existente": "EX",
                },
                {"codigo_usina": 8, "nome_usina": "GONE", "usina_existente": "NE"},
            ]
        )
        case, overrides = self._case(tmp_path, cadastro, confhd)
        with overrides:
            assert compute_prodt_sin_mean(case) == 1.0

    def test_per_stage_prodt_flat_without_temporal_overrides(
        self, tmp_path: Path
    ) -> None:
        """No CFUGA/CMONT override → every stage equals the constant SIN mean."""
        from novomodelo_bridge.core.productivity import equivalent_productivity
        from novomodelo_bridge.newave.converters.hydro import (
            compute_per_stage_prodt_sin_mean,
        )

        cadastro = self._cadastro(
            {
                1: {"produtibilidade_especifica": 0.009},
                2: {"produtibilidade_especifica": 0.011, "canal_fuga_medio": 280.0},
            }
        )
        confhd = self._confhd(
            [
                {"codigo_usina": 1, "nome_usina": "PLANT A", "usina_existente": "EX"},
                {"codigo_usina": 2, "nome_usina": "PLANT B", "usina_existente": "EX"},
            ]
        )
        dger = SimpleNamespace(
            ano_inicio_estudo=2024,
            mes_inicio_estudo=13 - 4,
            num_anos_estudo=1,
            num_anos_pos_estudo=0,
        )
        horizon = study_horizon(cast("Dger", dger))
        case, overrides = self._case(tmp_path, cadastro, confhd, horizon)
        with (
            overrides,
            patch(
                "novomodelo_bridge.newave.converters.hydro.productivity._extract_temporal_overrides",
                return_value={},
            ),
        ):
            per_stage = compute_per_stage_prodt_sin_mean(case)

        base = (
            equivalent_productivity(cadastro.loc[1])
            + equivalent_productivity(cadastro.loc[2])
        ) / 2
        assert len(per_stage) == 4
        assert all(v == pytest.approx(base) for v in per_stage)

    def test_per_stage_prodt_routes_overrides_and_averages_per_stage(
        self, tmp_path: Path
    ) -> None:
        """A plant carrying a CFUGA override drifts; the SIN mean tracks it per
        stage."""
        from novomodelo_bridge.core.productivity import equivalent_productivity
        from novomodelo_bridge.newave.converters.hydro import (
            compute_per_stage_prodt_sin_mean,
        )

        cadastro = self._cadastro({1: {}, 2: {"produtibilidade_especifica": 0.011}})
        confhd = self._confhd(
            [
                {"codigo_usina": 1, "nome_usina": "PLANT A", "usina_existente": "EX"},
                {"codigo_usina": 2, "nome_usina": "PLANT B", "usina_existente": "EX"},
            ]
        )

        def fake_series(hreg, base, drops, case, total_stages):
            # Plants with a routed CFUGA/CMONT override drift per stage; others flat.
            if drops:
                return [base, base * 1.02, base * 0.98][:total_stages]
            return [base] * total_stages

        dger = SimpleNamespace(
            ano_inicio_estudo=2024,
            mes_inicio_estudo=13 - 3,
            num_anos_estudo=1,
            num_anos_pos_estudo=0,
        )
        horizon = study_horizon(cast("Dger", dger))
        case, overrides = self._case(tmp_path, cadastro, confhd, horizon)
        with (
            overrides,
            patch(
                "novomodelo_bridge.newave.converters.hydro.productivity._extract_temporal_overrides",
                return_value={1: [{"type": "CFUGA"}]},
            ),
            patch(
                "novomodelo_bridge.newave.converters.hydro.productivity._per_stage_equivalent_productivities",
                side_effect=fake_series,
            ),
        ):
            per_stage = compute_per_stage_prodt_sin_mean(case)

        b1 = equivalent_productivity(cadastro.loc[1])
        b2 = equivalent_productivity(cadastro.loc[2])
        expected = [
            (b1 + b2) / 2,
            (b1 * 1.02 + b2) / 2,
            (b1 * 0.98 + b2) / 2,
        ]
        assert per_stage == pytest.approx(expected)

    @staticmethod
    def _entering_plant_case_inputs(
        *,
        existing_plant: bool = True,
        filling: tuple[str, int] | None = ("2024-09", 1),
        machine: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, object]:
        """An EX plant (1) and an NE plant (2) over a Sep–Dec 2024 horizon.

        *filling* is the NE plant's (first month, months), by default over at
        stage 1; its only machine enters in Nov 2024, stage 2. ``None`` leaves out
        the filling dates, ``machine=False`` the machine's, and
        ``existing_plant=False`` the EX plant.
        """
        confhd = pd.DataFrame(
            [
                {"codigo_usina": 1, "nome_usina": "EXISTING", "usina_existente": "EX"},
                {"codigo_usina": 2, "nome_usina": "ENTERING", "usina_existente": "NE"},
            ]
        )
        start, months = (
            (pd.Timestamp(filling[0]), filling[1])
            if filling is not None
            else (pd.NaT, float("nan"))
        )
        exph = pd.DataFrame(
            {
                "codigo_usina": [2, 2],
                "data_inicio_enchimento": [start, pd.NaT],
                "duracao_enchimento": [months, float("nan")],
                "volume_morto": [0.0 if filling is not None else float("nan")] * 2,
                "data_entrada_operacao": [
                    pd.NaT,
                    pd.Timestamp(2024, 11, 1) if machine else pd.NaT,
                ],
                "conjunto_maquina_entrada": [float("nan"), 1.0],
            }
        )
        dger = SimpleNamespace(
            ano_inicio_estudo=2024,
            mes_inicio_estudo=9,
            num_anos_estudo=1,
            num_anos_pos_estudo=0,
        )
        return (
            confhd if existing_plant else confhd.iloc[1:],
            exph,
            study_horizon(cast("Dger", dger)),
        )

    def _entering_plant_case(
        self, tmp_path: Path, cadastro: pd.DataFrame, **inputs: Any
    ):
        confhd, exph, horizon = self._entering_plant_case_inputs(**inputs)
        hidr_obj = MagicMock()
        hidr_obj.cadastro = cadastro
        confhd_obj = MagicMock()
        confhd_obj.usinas = confhd
        exph_obj = MagicMock()
        exph_obj.expansoes = exph
        case = make_case(
            tmp_path, hidr=hidr_obj, confhd=confhd_obj, exph=exph_obj, horizon=horizon
        )
        overrides = patch(
            "novomodelo_bridge.newave.converters.hydro.productivity._apply_permanent_overrides",
            new=lambda cadastro, case: cadastro,
        )
        return case, overrides

    @pytest.mark.parametrize(
        ("inputs", "entry"),
        [
            pytest.param({}, 1, id="filling-ends-before-first-machine"),
            pytest.param({"filling": ("2024-08", 2)}, 1, id="filling-from-pre-study"),
            pytest.param({"filling": ("2024-05", 2)}, 0, id="filled-before-the-study"),
            pytest.param({"machine": False}, 1, id="filling-without-machine"),
            pytest.param({"filling": None}, 2, id="no-filling-joins-at-first-machine"),
            pytest.param(
                {"filling": None, "machine": False}, 4, id="no-filling-nor-machine"
            ),
        ],
    )
    def test_prodt_sin_means_count_an_ne_plant_from_its_entry(
        self, tmp_path: Path, inputs: dict[str, Any], entry: int
    ) -> None:
        """An NE plant joins the SIN mean, numerator and denominator, at the
        stage after its filling ends, or at its first machine when it has no
        filling. The global value is the first stage's mean."""
        from novomodelo_bridge.core.productivity import equivalent_productivity
        from novomodelo_bridge.newave.converters.hydro import (
            compute_per_stage_prodt_sin_mean,
            compute_prodt_sin_mean,
        )

        cadastro = self._cadastro({1: {}, 2: {"produtibilidade_especifica": 0.004}})
        case, overrides = self._entering_plant_case(tmp_path, cadastro, **inputs)
        with (
            overrides,
            patch(
                "novomodelo_bridge.newave.converters.hydro.productivity._extract_temporal_overrides",
                return_value={},
            ),
        ):
            per_stage = compute_per_stage_prodt_sin_mean(case)
            overall = compute_prodt_sin_mean(case)

        b1 = equivalent_productivity(cadastro.loc[1])
        b2 = equivalent_productivity(cadastro.loc[2])
        assert per_stage == pytest.approx([b1] * entry + [(b1 + b2) / 2] * (4 - entry))
        assert overall == pytest.approx(per_stage[0])

    def test_per_stage_prodt_is_one_on_a_stage_without_an_operating_plant(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.core.productivity import equivalent_productivity
        from novomodelo_bridge.newave.converters.hydro import (
            compute_per_stage_prodt_sin_mean,
        )

        cadastro = self._cadastro({2: {"produtibilidade_especifica": 0.004}})
        case, overrides = self._entering_plant_case(
            tmp_path, cadastro, existing_plant=False
        )
        with (
            overrides,
            patch(
                "novomodelo_bridge.newave.converters.hydro.productivity._extract_temporal_overrides",
                return_value={},
            ),
        ):
            per_stage = compute_per_stage_prodt_sin_mean(case)

        b2 = equivalent_productivity(cadastro.loc[2])
        assert per_stage == pytest.approx([1.0, b2, b2, b2])

    def test_max_prodtacum_sin_picks_cascade_max(self, tmp_path: Path) -> None:
        """Accumulated productivity peaks at the head of the longest cascade."""
        from novomodelo_bridge.core.productivity import compute_productivity
        from novomodelo_bridge.newave.converters.constraints import (
            compute_max_prodtacum_sin,
        )

        # Cascade A(1) → B(2) → terminal; C(3) standalone.
        cadastro = self._cadastro({1: {}, 2: {}, 3: {}})
        confhd = self._confhd(
            [
                {
                    "codigo_usina": 1,
                    "nome_usina": "A",
                    "usina_existente": "EX",
                    "codigo_usina_jusante": 2,
                },
                {
                    "codigo_usina": 2,
                    "nome_usina": "B",
                    "usina_existente": "EX",
                    "codigo_usina_jusante": 0,
                },
                {
                    "codigo_usina": 3,
                    "nome_usina": "C",
                    "usina_existente": "EX",
                    "codigo_usina_jusante": 0,
                },
            ]
        )
        case, overrides = self._case(
            tmp_path,
            cadastro,
            confhd,
            overrides_target="novomodelo_bridge.newave.converters.constraints._apply_permanent_overrides",
        )
        with overrides:
            result = compute_max_prodtacum_sin(case)

        def own(code: int) -> float:
            hreg = cadastro.loc[code]
            useful = float(hreg["volume_maximo"]) - float(hreg["volume_minimo"])
            return compute_productivity(hreg, useful_volume_override=useful)

        acc_a = own(1) + own(2)  # A accumulates B downstream
        assert result == pytest.approx(max(acc_a, own(2), own(3)))

    def test_max_prodtacum_sin_takes_daily_plant_at_reference_volume(
        self, tmp_path: Path
    ) -> None:
        """A 'D' plant's altura máxima is the point at volume_referencia, not vol_max."""
        from novomodelo_bridge.core.productivity import compute_productivity
        from novomodelo_bridge.newave.converters.constraints import (
            compute_max_prodtacum_sin,
        )

        cadastro = self._cadastro({1: {}})
        cadastro.loc[1, "tipo_regulacao"] = "D"
        cadastro.loc[1, "volume_referencia"] = 400.0
        confhd = self._confhd(
            [
                {
                    "codigo_usina": 1,
                    "nome_usina": "A",
                    "usina_existente": "EX",
                    "codigo_usina_jusante": 0,
                },
            ]
        )
        case, overrides = self._case(
            tmp_path,
            cadastro,
            confhd,
            overrides_target="novomodelo_bridge.newave.converters.constraints._apply_permanent_overrides",
        )
        with overrides:
            result = compute_max_prodtacum_sin(case)

        hreg = cadastro.loc[1]
        useful = float(hreg["volume_maximo"]) - float(hreg["volume_minimo"])
        assert result == pytest.approx(compute_productivity(hreg))
        assert result != pytest.approx(
            compute_productivity(hreg, useful_volume_override=useful)
        )

    def test_max_prodtacum_sin_propagates_read_error(self, tmp_path: Path) -> None:
        from novomodelo_bridge.newave.converters.constraints import (
            compute_max_prodtacum_sin,
        )

        case = make_case(tmp_path)
        case.__dict__.pop("hidr", None)
        with patch("novomodelo_bridge.newave.case.Hidr") as mh:
            mh.read.side_effect = OSError("no file")
            with pytest.raises(OSError, match="no file"):
                compute_max_prodtacum_sin(case)


class TestConvertProductionModels:
    """Unit tests for ``convert_production_models``."""

    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1],
            hydro_codes=[1, 2],
            thermal_codes=[],
        )

    def _base_case(
        self,
        tmp_path: Path,
        *,
        modif=None,
        modified: Collection[int] = (),
        ano_inicio: int = 2025,
        mes_inicio: int = 1,
        num_anos: int = 5,
    ):
        """Build a case with hidr/confhd/dger mocks (and optional modif).

        Pass *modif* as a mock reader object; the matching path is set so the
        ``case.files.modif`` guard sees a present file.
        """
        mock_hidr = MagicMock()
        mock_hidr.cadastro = _make_hidr_cadastro()

        mock_confhd = MagicMock()
        mock_confhd.usinas = _make_confhd_df(modified=modified)

        mock_dger = _make_prod_model_dger_mock(
            ano_inicio=ano_inicio,
            mes_inicio=mes_inicio,
            num_anos=num_anos,
            num_anos_pos=0,
        )

        parsed: dict = {"hidr": mock_hidr, "confhd": mock_confhd, "dger": mock_dger}
        if modif is not None:
            parsed["modif"] = modif
            files = make_nw_files(tmp_path, modif=tmp_path / "modif.dat")
        else:
            files = make_nw_files(tmp_path)
        return make_case(files, **parsed)

    def test_returns_all_hydros_when_no_modif(self, tmp_path: Path) -> None:
        """No MODIF.DAT: every hydro still gets a single-range entry.

        Novomodelo HEAD requires the productivity for every hydro to live in
        ``hydro_production_models.json`` (it was removed from hydros.json
        generation block), so we always emit an entry per plant.
        """
        case = self._base_case(tmp_path)

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())
        assert result is not None
        models = result["production_models"]
        assert len(models) == 2  # USINA_A and USINA_B
        for model in models:
            assert model["selection_mode"] == "stage_ranges"
            ranges = model["stage_ranges"]
            assert len(ranges) == 1
            assert ranges[0]["start_stage_id"] == 0
            assert ranges[0]["end_stage_id"] is None
            # Productivity now lives in hydro_energy_productivity.parquet,
            # not in the JSON stage_range entries.
            assert "productivity_mw_per_m3s" not in ranges[0]

    def test_returns_all_hydros_when_no_cfuga_cmont(self, tmp_path: Path) -> None:
        """MODIF.DAT present but only VAZMINT overrides -> per-hydro entries with single
        range."""
        import datetime

        vazmint_rec = MagicMock()
        type(vazmint_rec).__name__ = "VAZMINT"
        vazmint_rec.data_inicio = datetime.datetime(2025, 3, 1)
        vazmint_rec.vazao = 50.0

        mock_modif = modif_mock((1, [vazmint_rec]))

        case = self._base_case(tmp_path, modif=mock_modif, modified=[1])

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())
        assert result is not None
        models = result["production_models"]
        # Both hydros still get an entry, each with one stage range
        # covering the whole horizon (no CFUGA/CMONT temporal overrides).
        assert len(models) == 2
        for model in models:
            ranges = model["stage_ranges"]
            assert len(ranges) == 1
            assert ranges[0]["end_stage_id"] is None

    def test_single_cfuga_override_two_ranges(self, tmp_path: Path) -> None:
        """One CFUGA override at stage 3 -> two stage_ranges (base then overridden)."""
        cfuga_rec = _make_cfuga_rec(month=4, year=2025, nivel=60.0)

        mock_modif = modif_mock((1, [cfuga_rec]))

        # Study: start Jan 2025, 5 years -> 60 stages total.
        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=5,
        )

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())

        assert result is not None
        assert "production_models" in result
        models = result["production_models"]
        # JSON now carries only model selection — productivity moved to
        # hydro_energy_productivity.parquet. Both USINA_A and USINA_B emit
        # one model-only stage_range entry; per-stage variation for USINA_A's
        # CFUGA override is asserted via TestConvertHydroEnergyProductivity.
        assert len(models) == 2

        model_a = next(m for m in models if m["hydro_id"] == 1)
        assert model_a["selection_mode"] == "stage_ranges"
        ranges = model_a["stage_ranges"]
        assert len(ranges) == 1
        assert ranges[0]["start_stage_id"] == 0
        assert ranges[0]["end_stage_id"] is None
        assert ranges[0]["model"] == "constant_productivity"
        assert "productivity_mw_per_m3s" not in ranges[0]

    def test_cmont_override_bypasses_polynomial(self, tmp_path: Path) -> None:
        """CMONT override at stage 0 -> single stage_range using cmont as height."""
        cmont_rec = _make_cmont_rec(month=1, year=2025, nivel=400.0)

        mock_modif = modif_mock((1, [cmont_rec]))

        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=5,
        )

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())

        assert result is not None
        models = result["production_models"]
        # JSON has model-only entries — productivity moved to the parquet.
        assert len(models) == 2
        model_a = next(m for m in models if m["hydro_id"] == 1)
        ranges = model_a["stage_ranges"]
        assert len(ranges) == 1
        assert ranges[0]["start_stage_id"] == 0
        assert ranges[0]["end_stage_id"] is None
        assert "productivity_mw_per_m3s" not in ranges[0]

    def test_multiple_overrides_three_ranges(self, tmp_path: Path) -> None:
        """Two CFUGA overrides -> three stage_ranges."""
        recs = [
            _make_cfuga_rec(month=6, year=2025, nivel=55.0),  # stage 5
            _make_cfuga_rec(month=1, year=2026, nivel=65.0),  # stage 12
        ]

        mock_modif = modif_mock((1, recs))

        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=5,
        )

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())

        assert result is not None
        # JSON now has a single model-only stage_range per hydro; the multiple
        # CFUGA breakpoints surface in hydro_energy_productivity.parquet.
        ranges = result["production_models"][0]["stage_ranges"]
        assert len(ranges) == 1
        assert ranges[0]["start_stage_id"] == 0
        assert ranges[0]["end_stage_id"] is None
        assert "productivity_mw_per_m3s" not in ranges[0]

    def test_output_sorted_by_hydro_id(self, tmp_path: Path) -> None:
        """production_models list is sorted ascending by hydro_id."""
        # Both plants have CFUGA overrides; plant codes 1 and 2 are the ids.
        mock_modif = modif_mock(  # plant 2's block first
            (2, [_make_cfuga_rec(month=6, year=2025, nivel=55.0)]),
            (1, [_make_cfuga_rec(month=3, year=2025, nivel=55.0)]),
        )

        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1, 2],
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=5,
        )

        from novomodelo_bridge.newave.converters.hydro import convert_production_models

        result = convert_production_models(case, self._make_id_map())

        assert result is not None
        ids = [m["hydro_id"] for m in result["production_models"]]
        assert ids == sorted(ids)


# ---------------------------------------------------------------------------
# Hydro energy productivity (parquet) conversion
# ---------------------------------------------------------------------------


class TestConvertHydroEnergyProductivity:
    """Per-(hydro, stage) ρ_eq override parquet for the novomodelo productivity-resolution
    contract."""

    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1],
            hydro_codes=[1, 2],
            thermal_codes=[],
        )

    def _base_case(
        self,
        tmp_path: Path,
        *,
        modif=None,
        modified: Collection[int] = (),
        volref_volumes: pd.DataFrame | None = None,
        ano_inicio: int = 2025,
        mes_inicio: int = 1,
        num_anos: int = 5,
    ):
        """Build a case with hidr/confhd/dger mocks plus optional modif/volref.

        *modif* is a mock reader object; *volref_volumes* is a DataFrame for the
        VolrefSaz reader. Matching file paths are set so the ``case.files.X``
        guards see present files.
        """
        mock_hidr = MagicMock()
        mock_hidr.cadastro = _make_hidr_cadastro()

        mock_confhd = MagicMock()
        mock_confhd.usinas = _make_confhd_df(modified=modified)

        mock_dger = _make_prod_model_dger_mock(
            ano_inicio=ano_inicio,
            mes_inicio=mes_inicio,
            num_anos=num_anos,
            num_anos_pos=0,
        )

        parsed: dict = {"hidr": mock_hidr, "confhd": mock_confhd, "dger": mock_dger}
        file_overrides: dict = {}
        if modif is not None:
            parsed["modif"] = modif
            file_overrides["modif"] = tmp_path / "modif.dat"
        if volref_volumes is not None:
            mock_volref = MagicMock()
            mock_volref.volumes = volref_volumes
            parsed["volref_saz"] = mock_volref
            file_overrides["volref_saz"] = tmp_path / "volref_saz.dat"
        return make_case(make_nw_files(tmp_path, **file_overrides), **parsed)

    def test_null_stage_row_per_hydro_when_no_overrides(self, tmp_path: Path) -> None:
        """Without CFUGA/CMONT: one NULL-stage_id row per hydro with base
        productivity."""
        case = self._base_case(tmp_path)

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())

        assert table.num_rows == 2
        assert table.column_names[:2] == ["hydro_id", "stage_id"]
        stage_ids = table["stage_id"].to_pylist()
        assert stage_ids == [None, None]
        prods = table["equivalent_productivity_mw_per_m3s"].to_pylist()
        # USINA_A: v_65=685, poly(685)=368.5, net_drop=318.5, ρ=0.9 * 318.5
        assert prods[0] == pytest.approx(0.9 * 318.5)

    def test_per_stage_rows_for_cfuga_override(self, tmp_path: Path) -> None:
        """CFUGA at stage 3 → per-stage rows for the full horizon; stages [0..2] use
        base."""
        cfuga_rec = _make_cfuga_rec(month=4, year=2025, nivel=60.0)
        mock_modif = modif_mock((1, [cfuga_rec]))

        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=5,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())

        # USINA_A (hydro_id=1): 60 per-stage rows. USINA_B (hydro_id=2): 1 NULL row.
        rows = table.to_pylist()
        a_rows = [r for r in rows if r["hydro_id"] == 1]
        b_rows = [r for r in rows if r["hydro_id"] == 2]
        assert len(a_rows) == 60  # 5 years * 12 months
        assert len(b_rows) == 1
        assert b_rows[0]["stage_id"] is None

        # USINA_A is tipo_regulacao="M", so compute_productivity evaluates the
        # cota polynomial at v_65 = vmin + 0.65·useful = 100 + 0.65·900 = 685.
        # h(685) = 300 + 0.1·685 = 368.5.  CFUGA overrides canal_fuga from
        # cadastro's 50.0 to 60.0 starting at stage 3.
        base = 0.9 * (368.5 - 50.0)
        override = 0.9 * (368.5 - 60.0)
        # Stages 0..2 = base, stages 3..59 = override.
        a_by_stage = {
            r["stage_id"]: r["equivalent_productivity_mw_per_m3s"] for r in a_rows
        }
        assert a_by_stage[0] == pytest.approx(base)
        assert a_by_stage[2] == pytest.approx(base)
        assert a_by_stage[3] == pytest.approx(override)
        assert a_by_stage[59] == pytest.approx(override)

    def test_seasonal_volref_emits_per_stage_rows(self, tmp_path: Path) -> None:
        """volref_saz row with non-zero values → per-stage ρ computed at
        ``vol_min + volref[month]`` for that calendar month."""
        # USINA_A: seasonal row (every month has its own useful volume).
        # USINA_B: not present in the file → falls back to altura_65 default.
        volref_df = pd.DataFrame(
            {
                "codigo_usina": [1] * 12,
                "nome_usina": ["USINA_A"] * 12,
                "mes": list(range(1, 13)),
                # Useful volumes (hm³ above vol_min=100): 100, 200, ..., 1200
                "valor": [float(100 * m) for m in range(1, 13)],
            }
        )

        case = self._base_case(
            tmp_path,
            volref_volumes=volref_df,
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=1,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())
        rows = table.to_pylist()
        a_rows = [r for r in rows if r["hydro_id"] == 1]
        b_rows = [r for r in rows if r["hydro_id"] == 2]

        # USINA_A: 12 per-stage rows (1 year * 12 months); USINA_B: 1 null row.
        assert len(a_rows) == 12
        assert len(b_rows) == 1
        assert b_rows[0]["stage_id"] is None

        # USINA_A stage 0 = calendar month 1, useful=100, V=200, h(V)=320, drop=270,
        # ρ=243.
        by_stage = {
            r["stage_id"]: r["equivalent_productivity_mw_per_m3s"] for r in a_rows
        }
        # ρ_esp=0.9, cf=50, h(v)=300+0.1v
        for stage in range(12):
            useful = 100.0 * (stage + 1)
            expected = 0.9 * ((300.0 + 0.1 * (100.0 + useful)) - 50.0)
            assert by_stage[stage] == pytest.approx(expected)

    def test_seasonal_volref_all_zero_row_falls_back_to_altura_65(
        self, tmp_path: Path
    ) -> None:
        """All-zero volref_saz row is the source model's "no seasonal reference"
        sentinel:
        emit a single null-stage row with the altura_65 productivity."""
        volref_df = pd.DataFrame(
            {
                "codigo_usina": [1] * 12 + [2] * 12,
                "nome_usina": ["USINA_A"] * 12 + ["USINA_B"] * 12,
                "mes": list(range(1, 13)) * 2,
                # USINA_A all zeros (sentinel); USINA_B all zeros (sentinel).
                "valor": [0.0] * 24,
            }
        )

        case = self._base_case(
            tmp_path,
            volref_volumes=volref_df,
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=1,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())
        rows = table.to_pylist()
        assert len(rows) == 2
        for r in rows:
            assert r["stage_id"] is None
        # Both fall back to the altura_65 default.
        a_row = next(r for r in rows if r["hydro_id"] == 1)
        assert a_row["equivalent_productivity_mw_per_m3s"] == pytest.approx(0.9 * 318.5)

    def test_seasonal_volref_zero_month_inside_nonzero_row_uses_vmin(
        self, tmp_path: Path
    ) -> None:
        """A zero entry within a row that has some non-zero months means
        "operate at vol_min" for that month — distinct from the altura_65
        fallback used for an entirely all-zero row."""
        # USINA_A: month 1 = 0 (V=vmin); month 2 = 500 (V=vmin+500); rest = 0.
        # Plant is kept because at least one month is non-zero.
        valor = [0.0] * 12
        valor[1] = 500.0  # month 2
        volref_df = pd.DataFrame(
            {
                "codigo_usina": [1] * 12,
                "nome_usina": ["USINA_A"] * 12,
                "mes": list(range(1, 13)),
                "valor": valor,
            }
        )

        case = self._base_case(
            tmp_path,
            volref_volumes=volref_df,
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=1,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())
        rows = table.to_pylist()
        a_rows = sorted(
            (r for r in rows if r["hydro_id"] == 1),
            key=lambda r: r["stage_id"],
        )
        # Stage 0 = month 1 (volref=0) → V=vmin=100, h=310, drop=260, ρ=234.
        assert a_rows[0]["equivalent_productivity_mw_per_m3s"] == pytest.approx(
            0.9 * (300.0 + 0.1 * 100.0 - 50.0)
        )
        # Stage 1 = month 2 (volref=500) → V=600, h=360, drop=310, ρ=279.
        assert a_rows[1]["equivalent_productivity_mw_per_m3s"] == pytest.approx(
            0.9 * (300.0 + 0.1 * 600.0 - 50.0)
        )

    def test_seasonal_volref_combined_with_cfuga_override(self, tmp_path: Path) -> None:
        """Seasonal volref and CFUGA must compose: each stage uses the
        month's reference volume AND the active canal_fuga override."""
        # CFUGA effective from month 6 (stage 5) onward — canal_fuga 50 → 60.
        cfuga_rec = _make_cfuga_rec(month=6, year=2025, nivel=60.0)
        mock_modif = modif_mock((1, [cfuga_rec]))

        # Seasonal volref: every month useful=200 → V=300, h=330.
        volref_df = pd.DataFrame(
            {
                "codigo_usina": [1] * 12,
                "nome_usina": ["USINA_A"] * 12,
                "mes": list(range(1, 13)),
                "valor": [200.0] * 12,
            }
        )

        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            volref_volumes=volref_df,
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=1,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())
        rows = [r for r in table.to_pylist() if r["hydro_id"] == 1]
        by_stage = {
            r["stage_id"]: r["equivalent_productivity_mw_per_m3s"] for r in rows
        }
        # Stages 0..4: cf=50, V=300, h=330, drop=280, ρ=252.
        pre = 0.9 * (300.0 + 0.1 * 300.0 - 50.0)
        # Stages 5..11: cf=60, drop=270, ρ=243.
        post = 0.9 * (300.0 + 0.1 * 300.0 - 60.0)
        assert by_stage[0] == pytest.approx(pre)
        assert by_stage[4] == pytest.approx(pre)
        assert by_stage[5] == pytest.approx(post)
        assert by_stage[11] == pytest.approx(post)

    def test_integrated_column_is_the_mean_head_productivity(
        self, tmp_path: Path
    ) -> None:
        """A monthly reservoir's integrated value averages the head over
        [vmin, vmax], not the v_65 point of the ρ_eq column."""
        case = self._base_case(tmp_path)

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        rows = convert_hydro_energy_productivity(case, self._make_id_map()).to_pylist()

        integrated = {
            r["hydro_id"]: r["integrated_equivalent_productivity_mw_per_m3s"]
            for r in rows
        }
        # h(v) = 300 + 0.1·v is linear, so the mean head is h at mid-range.
        assert integrated[1] == pytest.approx(0.9 * (300.0 + 0.1 * 550.0 - 50.0))
        assert integrated[2] == pytest.approx(0.85 * (300.0 + 0.1 * 275.0 - 50.0))

    def test_integrated_column_takes_run_of_river_point_head(
        self, tmp_path: Path
    ) -> None:
        """A "D" plant's integrated value is the point head at volume_referencia."""
        case = self._base_case(tmp_path)
        case.hidr.cadastro.loc[2, "tipo_regulacao"] = "D"
        case.hidr.cadastro.loc[2, "volume_referencia"] = 400.0

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        rows = convert_hydro_energy_productivity(case, self._make_id_map()).to_pylist()

        b_row = next(r for r in rows if r["hydro_id"] == 2)
        assert b_row["integrated_equivalent_productivity_mw_per_m3s"] == pytest.approx(
            0.85 * (300.0 + 0.1 * 400.0 - 50.0)
        )

    def test_integrated_column_follows_cfuga_but_not_volref_saz(
        self, tmp_path: Path
    ) -> None:
        """CFUGA moves the integrated value from its stage on; VOLREF_SAZ moves
        only the point ρ_eq."""
        cfuga_rec = _make_cfuga_rec(month=4, year=2025, nivel=60.0)
        mock_modif = modif_mock((1, [cfuga_rec]))
        volref_df = pd.DataFrame(
            {
                "codigo_usina": [1] * 12,
                "nome_usina": ["USINA_A"] * 12,
                "mes": list(range(1, 13)),
                "valor": [float(100 * m) for m in range(1, 13)],
            }
        )
        case = self._base_case(
            tmp_path,
            modif=mock_modif,
            modified=[1],
            volref_volumes=volref_df,
            ano_inicio=2025,
            mes_inicio=1,
            num_anos=1,
        )

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        rows = convert_hydro_energy_productivity(case, self._make_id_map()).to_pylist()

        by_stage = {
            r["stage_id"]: r["integrated_equivalent_productivity_mw_per_m3s"]
            for r in rows
            if r["hydro_id"] == 1
        }
        assert len(by_stage) == 12
        base = 0.9 * (355.0 - 50.0)
        override = 0.9 * (355.0 - 60.0)
        assert [by_stage[s] for s in range(3)] == pytest.approx([base] * 3)
        assert [by_stage[s] for s in range(3, 12)] == pytest.approx([override] * 9)

    def test_other_override_columns_are_null(self, tmp_path: Path) -> None:
        """reference_outflow_m3s / ρ_esp columns are NULL, and no
        ``reference_volume_hm3`` column is emitted: V_ref lives in
        ``hydro_production_models.json``.
        """
        case = self._base_case(tmp_path)

        from novomodelo_bridge.newave.converters.hydro import (
            convert_hydro_energy_productivity,
        )

        table = convert_hydro_energy_productivity(case, self._make_id_map())

        assert "reference_volume_hm3" not in table.column_names
        for col in (
            "reference_outflow_m3s",
            "specific_productivity_mw_per_m3s_per_m",
        ):
            assert all(v is None for v in table[col].to_pylist())


# ---------------------------------------------------------------------------
# _parse_fpha_plane_reduction: structured-diagnostic coverage
# ---------------------------------------------------------------------------
#
# The parsing behaviour itself (angle/distance methods, commented lines, no
# file present) is covered by TestParseFphaPlaneReduction in
# tests/newave/test_fpha_conversion.py, the established home for the FPHA converters;
# this class covers only the multiple-active-methods diagnostic.


class TestParseFphaPlaneReductionDiagnostics:
    """Structured-diagnostic coverage for the multiple-active-methods warning."""

    def _case_with_text(self, tmp_path: Path, text: str):
        path = tmp_path / "tratamento-fpha.csv"
        path.write_text(text, encoding="utf-8")
        return make_case(make_nw_files(tmp_path, tratamento_fpha=path))

    _MULTI_METHOD_TEXT = (
        "HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES-ANGULO-PADRAO; 1.0\n"
        "HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES-DISTANCIA-PADRAO; 0.002\n"
    )

    def test_multiple_methods_emits_one_diagnostic_using_the_first(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.newave.converters.hydro import (
            _parse_fpha_plane_reduction,
        )

        case = self._case_with_text(tmp_path, self._MULTI_METHOD_TEXT)

        with dx.collect() as collected:
            result = _parse_fpha_plane_reduction(case)

        assert result == {"method": "angle", "tolerance_deg": 1.0}
        assert len(collected) == 1
        diag = collected[0]
        assert diag.code == "fpha-plane-reduction-multiple-methods"
        assert diag.severity is Severity.WARNING
        assert diag.category == "Production model"
        assert diag.table is None
        assert "tratamento-fpha.csv" in diag.summary
        assert "angle" in diag.summary

        assert_no_repo_internal_leaks(collected)

    def test_single_method_emits_no_diagnostic(self, tmp_path: Path) -> None:
        from novomodelo_bridge.newave.converters.hydro import (
            _parse_fpha_plane_reduction,
        )

        case = self._case_with_text(
            tmp_path, "HIDRELETRICA-FPHA-METODO-REDUCAO-CORTES-ANGULO-PADRAO; 1.0\n"
        )

        with dx.collect() as collected:
            _parse_fpha_plane_reduction(case)

        assert collected == []

    def test_no_sink_fallback_logs_one_warning(self, tmp_path: Path, caplog) -> None:
        """With no active collect() sink, emit() degrades to a single logging
        record."""
        import logging

        from novomodelo_bridge.newave.converters.hydro import (
            _parse_fpha_plane_reduction,
        )

        case = self._case_with_text(tmp_path, self._MULTI_METHOD_TEXT)

        with caplog.at_level(logging.WARNING):
            _parse_fpha_plane_reduction(case)

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
