"""Cost-frame tests for ``comparators.decomp.results``.

Covers the DECOMP-side NPV/cost frames, scenario probabilities and
probability-weighting, the union of source-model and Novomodelo cost rows, and
the Overview tab's cost sections in ``build_decomp_dataset``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from idecomp.decomp import Relato

from novomodelo_bridge.comparators.charts import _COST_MAP
from novomodelo_bridge.comparators.charts.costs import _DECISION_THERMAL_ROWS
from novomodelo_bridge.comparators.decomp.results import (
    _DECISION_THERMAL_LABELS,
    _DELIVERY_THERMAL_LABELS,
    _NW_COST_LABELS,
    _bus_side,
    _cost_frames,
    _decomp_convergence_frame,
    _deficit_step_cost,
    _overview_cost_fields,
    _probability_weighted_stage_cost,
    _ree_result_comparisons,
    _scenario_probabilities,
    _union_cost_rows,
    _union_relato_reports,
    _weighted_group_mean,
    build_decomp_dataset,
)
from novomodelo_bridge.comparators.report_builder import build_comparison_report
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.bus_deficit import BusDeficitCurve
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.id_map import DecompIdMap
from tests.comparators.conftest import (
    _balance_fixture,
    _patch_aligned_frames,
    _ree_id_map,
)
from tests.comparators.test_decomp_results_performance import (
    _relato_convergence_frame,
)
from tests.conftest import make_decomp_case


def _relato_costs_frame() -> pl.DataFrame:
    """Two stages, two scenarios each -- known k$ values that pin the exact
    NPV dict and per-stage ``reference_sin`` magnitudes ``_cost_frames`` must produce.

    Per-stage means (across ``cenario``): stage 1 -> geracao_termica=120,
    custo_presente=600, custo_futuro=2200; stage 2 -> geracao_termica=100,
    custo_presente=400, custo_futuro=1200. The present-value factor is 1 and
    no contract is active. NPV (summed across stage, x1e3):
    GERACAO TERMICA=220_000, INTERCAMBIO=8_000, VERTIMENTO=12_000,
    TURBINAMENTO UHE=6_000, VIOLACAO DESVIO=16_000, and the unitemized
    remainder FOLGA RESTRICOES=738_000 (455 + 283 k$ stage means).
    """
    return pl.DataFrame(
        {
            "estagio": [1, 1, 2, 2],
            "cenario": [1, 2, 1, 2],
            "probabilidade": [0.5, 0.5, 0.5, 0.5],
            "custo_presente": [500.0, 700.0, 300.0, 500.0],
            "custo_presente_nominal": [500.0, 700.0, 300.0, 500.0],
            "custo_futuro": [2000.0, 2400.0, 1000.0, 1400.0],
            "geracao_termica": [100.0, 140.0, 80.0, 120.0],
            "contrato_importacao": [0.0, 0.0, 0.0, 0.0],
            "contrato_exportacao_minimo": [0.0, 0.0, 0.0, 0.0],
            "contrato_exportacao": [0.0, 0.0, 0.0, 0.0],
            "violacao_desvio": [10.0, 10.0, 6.0, 6.0],
            "penalidade_vertimento_reservatorio": [5.0, 5.0, 3.0, 3.0],
            "penalidade_vertimento_fio": [3.0, 3.0, 1.0, 1.0],
            "violacao_turbinamento_reservatorio": [1.0, 1.0, 1.0, 1.0],
            "violacao_turbinamento_fio": [2.0, 2.0, 2.0, 2.0],
            "penalidade_intercambio": [4.0, 4.0, 4.0, 4.0],
        }
    )


def _relato2_costs_frame() -> pl.DataFrame:
    """A scenario-fan (monthly) stage 3 with two **unequal-probability**
    openings, so its expected cost is genuinely probability-weighted rather
    than a 50/50 mean. stage 3 geracao_termica expectation:
    0.6*1000 + 0.4*500 = 800 k$ (weighted) vs 750 k$ (unweighted) -- the tests
    pin the weighted value. The stage's present-value factor is 0.9."""
    return pl.DataFrame(
        {
            "estagio": [3, 3],
            "cenario": [1, 2],
            "probabilidade": [0.6, 0.4],
            "custo_presente": [900.0, 450.0],
            "custo_presente_nominal": [1000.0, 500.0],
            "custo_futuro": [0.0, 0.0],
            "geracao_termica": [1000.0, 500.0],
            "contrato_importacao": [0.0, 0.0],
            "contrato_exportacao_minimo": [0.0, 0.0],
            "contrato_exportacao": [0.0, 0.0],
            "violacao_desvio": [0.0, 0.0],
            "penalidade_vertimento_reservatorio": [0.0, 0.0],
            "penalidade_vertimento_fio": [0.0, 0.0],
            "violacao_turbinamento_reservatorio": [0.0, 0.0],
            "violacao_turbinamento_fio": [0.0, 0.0],
            "penalidade_intercambio": [0.0, 0.0],
        }
    )


def _dec_oper_sist_frame(
    rows: list[tuple[int, int, int | None, int, float, float]],
) -> pl.DataFrame:
    """``read_dec_oper_sist`` rows from ``(estagio, cenario, patamar,
    codigo_submercado, duracao, deficit_MW)`` tuples; ``patamar=None`` is the
    stage aggregate row."""
    estagio, cenario, patamar, codigo, duracao, deficit = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "estagio": list(estagio),
            "cenario": list(cenario),
            "patamar": list(patamar),
            "codigo_submercado": list(codigo),
            "nome_submercado": [f"SUB{c}" for c in codigo],
            "duracao": list(duracao),
            "deficit_MW": list(deficit),
        },
        schema_overrides={"patamar": pl.Int64},
    )


def _no_deficit_frame() -> pl.DataFrame:
    return _dec_oper_sist_frame([(1, 1, 1, 1, 168.0, 0.0)])


def _one_curve(cost: float) -> BusDeficitCurve:
    """A one-curve subsystem over the one-stage, two-block frames below."""
    return BusDeficitCurve(0, (cost,), (((None,), (None,)),))


class TestCostFrames:
    """``_cost_frames`` -- the DECOMP-side NPV dict (R$) + the
    per-stage ``reference_sin`` cost rows (10^6 R$), reconciled from native k$."""

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        relato: pl.DataFrame | None = None,
        sist: pl.DataFrame | None = None,
    ) -> None:
        relato = _relato_costs_frame() if relato is None else relato
        sist = _no_deficit_frame() if sist is None else sist
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_args, **_kwargs: relato,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_args, **_kwargs: sist,
        )

    def test_kdollars_to_reais_reconciliation_on_both_unit_paths(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The TOP RISK guard, pinned in one place: a known k$ input
        must land at the correct magnitude on BOTH the ``reference_costs`` dict (R$,
        x1e3) and the ``reference_sin`` CTERM per-stage rows (10^6 R$, /1e3).
        ``geracao_termica`` aggregates to 220.0 k$ NPV (120 + 100 stage
        means), so the dict must read 220_000.0 R$; each stage's CTERM row
        must read that stage's mean k$ /1e3."""
        self._patch(monkeypatch)

        reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert reference_costs["GERACAO TERMICA"] == pytest.approx(220_000.0)
        cterm = {
            row["stage"]: row["value"]
            for row in reference_sin.filter(pl.col("variable") == "CTERM").iter_rows(
                named=True
            )
        }
        assert cterm == pytest.approx({1: 0.12, 2: 0.1})

    def test_relato2_scenario_fan_stage_is_unioned_in_and_probability_weighted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """relato2's monthly scenario-fan stage is unioned onto relato's weekly
        stages, and its expected cost uses the real (unequal) tree
        probabilities -- not a 50/50 mean."""
        self._patch(monkeypatch)  # weekly stages 1, 2
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_args, **_kwargs: _relato2_costs_frame(),  # fan stage 3
        )

        reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        cterm = {
            row["stage"]: row["value"]
            for row in reference_sin.filter(pl.col("variable") == "CTERM").iter_rows(
                named=True
            )
        }
        # The fan stage (3) is now present -- it was absent when only relato
        # (weeks 1-2) was read ...
        assert set(cterm) == {1, 2, 3}
        # ... and probability-weighted: 0.6*1000 + 0.4*500 = 800 k$ -> 0.8
        # (10^6 R$), NOT the unweighted 750 -> 0.75.
        assert cterm[3] == pytest.approx(0.8)
        # NPV thermal includes the fan stage at its present value:
        # (120 + 100 + 0.9 * 800) k$ x1e3.
        assert reference_costs["GERACAO TERMICA"] == pytest.approx(940_000.0)

    def test_absent_relato2_leaves_only_relato_stages(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A deck with no relato2 (empty frame) contributes no extra stage --
        the cost frames cover exactly relato's weeks."""
        self._patch(monkeypatch)

        _nw_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        stages = set(
            reference_sin.filter(pl.col("variable") == "CTERM")["stage"].to_list()
        )
        assert stages == {1, 2}

    def test_all_cost_map_categories_are_populated_with_known_magnitudes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {})

        assert reference_costs["INTERCAMBIO"] == pytest.approx(8_000.0)
        assert reference_costs["VERTIMENTO"] == pytest.approx(12_000.0)
        assert reference_costs["TURBINAMENTO UHE"] == pytest.approx(6_000.0)
        assert reference_costs["VIOLACAO DESVIO"] == pytest.approx(16_000.0)
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)
        assert "DEFICIT" not in reference_costs
        assert "CONTRATOS" not in reference_costs

    def test_parcels_are_discounted_by_the_stage_present_value_factor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The report's parcels are nominal; only its stage total has a
        present-value line. Stage 2's factor is 0.5 here, so its parcels count
        half in the NPV dict while its ``reference_sin`` rows stay nominal."""
        relato = _relato_costs_frame().with_columns(
            pl.when(pl.col("estagio") == 2)
            .then(pl.col("custo_presente") / 2.0)
            .otherwise(pl.col("custo_presente"))
            .alias("custo_presente")
        )
        self._patch(monkeypatch, relato=relato)

        reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        # (120 + 0.5 * 100) k$ x1e3.
        assert reference_costs["GERACAO TERMICA"] == pytest.approx(170_000.0)
        # (455 + 0.5 * 283) k$ x1e3.
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(596_500.0)
        coper = {
            row["stage"]: row["value"]
            for row in reference_sin.filter(pl.col("variable") == "COPER").iter_rows(
                named=True
            )
        }
        assert coper == pytest.approx({1: 0.6, 2: 0.4})

    def test_deficit_is_priced_from_the_block_rows_and_leaves_the_slack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Block deficit x duration x the subsystem's CD cost; the stage
        aggregate row (``patamar`` null) is not counted twice."""
        sist = _dec_oper_sist_frame(
            [
                (1, 1, 1, 1, 5.0, 10.0),
                (1, 1, 2, 1, 10.0, 2.0),
                (1, 1, None, 1, 15.0, 4.666),
                (1, 1, 1, 2, 5.0, 0.0),
            ]
        )
        self._patch(monkeypatch, sist=sist)

        reference_costs, _nw_sin, _gnl = _cost_frames(
            tmp_path, {1: _one_curve(1000.0), 2: _one_curve(2000.0)}
        )

        # (10 * 5 + 2 * 10) MWh x 1000 $/MWh = 70 k$ in scenario 1 of stage 1,
        # 35 k$ as the stage expectation.
        assert reference_costs["DEFICIT"] == pytest.approx(35_000.0)
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(703_000.0)

    def test_the_deficit_fills_the_curves_in_cost_order(self) -> None:
        assert _deficit_step_cost((1000.0,), (None,), 7.0) == pytest.approx(7000.0)
        assert _deficit_step_cost(
            (1.0, 2.0, 4.0), (2.0, 3.0, None), 10.0
        ) == pytest.approx(28.0)
        assert _deficit_step_cost(
            (1.0, 2.0, 4.0), (2.0, 3.0, None), 1.5
        ) == pytest.approx(1.5)
        assert _deficit_step_cost((1.0, 2.0), (0.0, None), 5.0) == pytest.approx(10.0)

    def test_a_two_curve_deficit_fills_the_cheap_curve_first(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sist = _dec_oper_sist_frame([(1, 1, 1, 1, 5.0, 10.0), (1, 1, 2, 1, 10.0, 2.0)])
        self._patch(monkeypatch, sist=sist)
        two_curves = BusDeficitCurve(0, (1000.0, 3000.0), (((4.0, None), (4.0, None)),))

        reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {1: two_curves})

        # Block 1: (4 x 1000 + 6 x 3000) $/h x 5 h = 110 k$; block 2: 2 MW x
        # 1000 $/MWh x 10 h = 20 k$; 130 k$ in scenario 1, 65 k$ expected.
        assert reference_costs["DEFICIT"] == pytest.approx(65_000.0)

    def test_the_deficit_is_priced_when_the_block_number_is_read_as_a_float(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sist = _dec_oper_sist_frame(
            [
                (1, 1, 1, 1, 5.0, 10.0),
                (1, 1, 2, 1, 10.0, 2.0),
                (1, 1, None, 1, 15.0, 4.666),
            ]
        ).with_columns(pl.col("patamar").cast(pl.Float64))
        self._patch(monkeypatch, sist=sist)
        two_curves = BusDeficitCurve(0, (1000.0, 3000.0), (((4.0, None), (4.0, None)),))

        reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {1: two_curves})

        assert reference_costs["DEFICIT"] == pytest.approx(65_000.0)

    def test_a_deficit_outside_the_calendar_leaves_the_slack_with_one_finding(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sist = _dec_oper_sist_frame([(1, 1, 1, 1, 5.0, 10.0), (1, 1, 3, 1, 5.0, 4.0)])
        self._patch(monkeypatch, sist=sist)

        with dx.collect() as collected:
            reference_costs, _nw_sin, _gnl = _cost_frames(
                tmp_path, {1: _one_curve(1000.0)}
            )

        assert "DEFICIT" not in reference_costs
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)
        [diag] = collected
        assert diag.code == "report-file-unreadable"
        assert "subsystem 1 a deficit at estagio 1, patamar 3" in " ".join(diag.notes)

    def test_a_float_block_number_outside_the_calendar_is_named_as_an_integer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sist = _dec_oper_sist_frame([(1, 1, 3, 1, 5.0, 4.0)]).with_columns(
            pl.col("patamar").cast(pl.Float64)
        )
        self._patch(monkeypatch, sist=sist)

        with dx.collect() as collected:
            _cost_frames(tmp_path, {1: _one_curve(1000.0)})

        [diag] = collected
        assert "estagio 1, patamar 3, which" in " ".join(diag.notes)

    def test_deficit_without_a_cd_cost_is_reported_and_stays_in_the_slack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sist = _dec_oper_sist_frame([(1, 1, 1, 3, 5.0, 10.0), (1, 1, 2, 3, 5.0, 4.0)])
        self._patch(monkeypatch, sist=sist)

        with dx.collect() as collected:
            reference_costs, _nw_sin, _gnl = _cost_frames(
                tmp_path, {1: _one_curve(1000.0)}
            )

        assert "DEFICIT" not in reference_costs
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)
        [diag] = [d for d in collected if d.code == "decomp-deficit-unpriced"]
        assert diag.severity is dx.Severity.WARNING
        assert diag.title == "Deficit in subsystems without a CD cost (1)"
        assert diag.table is not None
        assert diag.table.rows == [[3, "SUB3"]]

    @pytest.mark.parametrize(
        ("importacao", "exportacao_minimo", "exportacao", "term", "warned"),
        [
            # A take-or-pay export minimum counts as a cost, the rest as revenue.
            (1680.0, 8400.0, 16800.0, 1680.0, True),
            (0.0, 0.0, 16800.0, -16800.0, False),
            (840.0, 504.0, 504.0, 1344.0, True),
        ],
    )
    def test_contract_term_follows_the_stage_total(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        importacao: float,
        exportacao_minimo: float,
        exportacao: float,
        term: float,
        warned: bool,
    ) -> None:
        """Stage 1 carries the contracts, and its totals include their term,
        so the unitemized slack is unchanged."""
        stage_1 = pl.col("estagio") == 1
        relato = _relato_costs_frame().with_columns(
            pl.when(stage_1)
            .then(importacao)
            .otherwise(0.0)
            .alias("contrato_importacao"),
            pl.when(stage_1)
            .then(exportacao_minimo)
            .otherwise(0.0)
            .alias("contrato_exportacao_minimo"),
            pl.when(stage_1)
            .then(exportacao)
            .otherwise(0.0)
            .alias("contrato_exportacao"),
            *(
                pl.when(stage_1).then(pl.col(c) + term).otherwise(pl.col(c)).alias(c)
                for c in ("custo_presente", "custo_presente_nominal")
            ),
        )
        self._patch(monkeypatch, relato=relato)

        with dx.collect() as collected:
            reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {})

        assert reference_costs["CONTRATOS"] == pytest.approx(term * 1e3)
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)
        convention = [
            d for d in collected if d.code == "decomp-export-contract-cost-convention"
        ]
        assert bool(convention) is warned
        if warned:
            assert convention[0].severity is dx.Severity.WARNING
            assert f"2 × {exportacao_minimo * 1e3:,.0f} R$" in convention[0].summary

    def test_negative_remainder_reads_as_zero_slack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Print rounding can leave the stage total a hair below its parcels;
        the slack is a sum of non-negative penalties, so it never goes
        negative."""
        relato = _relato_costs_frame().with_columns(
            pl.lit(90.0).alias("custo_presente"),
            pl.lit(90.0).alias("custo_presente_nominal"),
        )
        self._patch(monkeypatch, relato=relato)

        reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {})

        assert "FOLGA RESTRICOES" not in reference_costs

    def test_coper_and_custo_futuro_rows_match_the_stage_means(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        _nw_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        coper = {
            row["stage"]: row["value"]
            for row in reference_sin.filter(pl.col("variable") == "COPER").iter_rows(
                named=True
            )
        }
        custo_futuro = {
            row["stage"]: row["value"]
            for row in reference_sin.filter(
                pl.col("variable") == "CUSTO_FUTURO"
            ).iter_rows(named=True)
        }
        assert coper == pytest.approx({1: 0.6, 2: 0.4})
        assert custo_futuro == pytest.approx({1: 2.2, 2: 1.2})

    def test_every_nw_costs_key_maps_to_a_known_cost_map_category(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No dead rows: every label ``_cost_frames`` can emit is a
        source-model label of ``charts._COST_MAP`` or of its decision-basis
        thermal rows."""
        self._patch(monkeypatch)

        reference_costs, _nw_sin, _gnl = _cost_frames(tmp_path, {})

        known_labels = {
            label
            for label, *_ in (
                *_DELIVERY_THERMAL_LABELS,
                *_DECISION_THERMAL_LABELS,
                *_NW_COST_LABELS,
            )
        }
        mapped_cost_map_keys = {
            k
            for _, nw_keys, _, _ in (*_COST_MAP, *_DECISION_THERMAL_ROWS)
            for k in nw_keys
        }
        assert reference_costs  # the fixture must exercise real categories
        assert set(reference_costs) <= known_labels
        assert known_labels <= mapped_cost_map_keys

    def test_every_nw_sin_variable_is_a_chart_consumed_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        _nw_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert set(reference_sin["variable"].unique().to_list()) <= {
            "COPER",
            "CUSTO_FUTURO",
            "CTERM",
        }

    def test_stage_column_stays_one_based(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        _nw_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert set(reference_sin["stage"].unique().to_list()) == {1, 2}

    def test_missing_relato_is_noted_and_leaves_both_frames_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``relato2`` alone yields no partial costs."""
        self._patch(monkeypatch)

        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise FileNotFoundError("no relato.rvN found")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs", _boom
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_args, **_kwargs: _relato2_costs_frame(),
        )

        with dx.collect() as collected:
            reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert reference_costs == {}
        assert reference_sin.is_empty()
        [diag] = collected
        assert (diag.code, diag.severity, diag.title) == (
            "report-file-missing",
            dx.Severity.INFO,
            "relato.rvN not found",
        )
        assert "cost breakdown" in diag.summary

    def test_relato_without_its_cost_table_is_one_warning_and_empty_frames(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise ValueError("relato.rv0 has no relatorio_operacao_custos table")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs", _boom
        )

        with dx.collect() as collected:
            reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert reference_costs == {}
        assert reference_sin.is_empty()
        [diag] = collected
        assert (diag.code, diag.severity, diag.title) == (
            "report-file-unreadable",
            dx.Severity.WARNING,
            "relato.rvN could not be read",
        )
        assert "cost breakdown" in diag.summary

    @pytest.mark.parametrize(
        ("error", "code"),
        [
            (FileNotFoundError("dec_oper_sist.csv not found"), "report-file-missing"),
            (ValueError("dec_oper_sist.csv parsed empty"), "report-file-unreadable"),
        ],
    )
    def test_unavailable_dec_oper_sist_leaves_the_deficit_in_the_slack(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: Exception,
        code: str,
    ) -> None:
        self._patch(monkeypatch)

        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise error

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist", _boom
        )

        with dx.collect() as collected:
            reference_costs, _nw_sin, _gnl = _cost_frames(
                tmp_path, {1: _one_curve(1000.0)}
            )

        assert "DEFICIT" not in reference_costs
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)
        assert reference_costs["GERACAO TERMICA"] == pytest.approx(220_000.0)
        assert [(d.code, d.title.split()[0]) for d in collected] == [
            (code, "dec_oper_sist.csv")
        ]


def _relato_costs_with_overlapping_fan_stage() -> pl.DataFrame:
    """`_relato_costs_frame`'s weekly stages 1-2, plus a deliberately WRONG
    row for the fan stage (3) that `_relato2_costs_frame` also covers --
    pins that relato2 is authoritative for any stage it covers, exactly like
    `_cost_frames`'s own union."""
    overlapping = pl.DataFrame(
        {
            "estagio": [3, 3],
            "cenario": [1, 2],
            "probabilidade": [0.9, 0.1],  # wrong -- must be superseded
            "custo_presente": [1.0, 1.0],
            "custo_presente_nominal": [1.0, 1.0],
            "custo_futuro": [1.0, 1.0],
            "geracao_termica": [1.0, 1.0],
            "contrato_importacao": [1.0, 1.0],
            "contrato_exportacao_minimo": [1.0, 1.0],
            "contrato_exportacao": [1.0, 1.0],
            "violacao_desvio": [1.0, 1.0],
            "penalidade_vertimento_reservatorio": [1.0, 1.0],
            "penalidade_vertimento_fio": [1.0, 1.0],
            "violacao_turbinamento_reservatorio": [1.0, 1.0],
            "violacao_turbinamento_fio": [1.0, 1.0],
            "penalidade_intercambio": [1.0, 1.0],
        }
    )
    return pl.concat([_relato_costs_frame(), overlapping], how="vertical")


def _dec_oper_gnl_frame() -> pl.DataFrame:
    """GNL delivered per (stage, scenario), k$: 30 in stage 1 and 20 in
    stage 2, on the stage rows; a block row that must not count."""
    return pl.DataFrame(
        {
            "estagio": [1, 1, 1, 2, 2],
            "cenario": [1, 2, 1, 1, 2],
            "patamar": [None, None, 1.0, None, None],
            "custo_geracao": [30.0, 30.0, 999.0, 20.0, 20.0],
        }
    )


def _relgnl_frame() -> pl.DataFrame:
    """GNL committed per (stage, scenario), k$: stage 1 commits weeks 10 and
    11 (10 + 15) beside a pre-study week and the monthly summary that must not
    count; stage 2 commits its month, 50 and 30 by scenario."""
    weeks = ["Sem  9*", "Sem 10", "Sem 11", "MENSAL"]
    return pl.DataFrame(
        {
            "estagio": [1] * 8 + [2, 2],
            "cenario": [1] * 4 + [2] * 4 + [1, 2],
            "semana": [*weeks, *weeks, "Mes  4", "Mes  4"],
            "custo": [40.0, 10.0, 15.0, 65.0] * 2 + [50.0, 30.0],
        }
    )


class TestCostFramesDecisionBasis:
    """``_cost_frames`` on a deck with GNL plants: the thermal cost split, and
    GNL moved from delivery to commitment as DECOMP's ``*COP`` books it."""

    @staticmethod
    def _patch(
        monkeypatch: pytest.MonkeyPatch,
        relato: pl.DataFrame | None = None,
        relgnl: pl.DataFrame | None = None,
    ) -> None:
        relato = _relato_costs_frame() if relato is None else relato
        results = "novomodelo_bridge.comparators.decomp.results"
        monkeypatch.setattr(f"{results}.read_relato_costs", lambda *_: relato)
        monkeypatch.setattr(
            f"{results}.read_dec_oper_sist", lambda *_: _no_deficit_frame()
        )
        monkeypatch.setattr(
            f"{results}.read_dec_oper_gnl", lambda *_: _dec_oper_gnl_frame()
        )

        def _relgnl(case_dir: Path) -> pl.DataFrame:
            if relgnl is None:
                raise FileNotFoundError(f"no relgnl.rvN found in {case_dir}")
            return relgnl

        monkeypatch.setattr(f"{results}.read_relgnl_operation", _relgnl)

    @staticmethod
    def _stage_values(reference_sin: pl.DataFrame, variable: str) -> dict[int, float]:
        rows = reference_sin.filter(pl.col("variable") == variable)
        return dict(zip(rows["stage"].to_list(), rows["value"].to_list(), strict=True))

    def test_splits_the_thermal_cost_and_discounts_each_part(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Stage 2 is discounted by half: without GNL 90 + 0.5 x 80, committed
        25 + 0.5 x 40, delivered 30 + 0.5 x 20 k$."""
        relato = _relato_costs_frame().with_columns(
            pl.when(pl.col("estagio") == 2)
            .then(pl.col("custo_presente") * 0.5)
            .otherwise(pl.col("custo_presente"))
            .alias("custo_presente")
        )
        self._patch(monkeypatch, relato=relato, relgnl=_relgnl_frame())

        reference_costs, _nw_sin, gnl_delivered = _cost_frames(tmp_path, {}, gnl=True)

        assert "GERACAO TERMICA" not in reference_costs
        assert reference_costs["TERMICA SEM GNL"] == pytest.approx(130_000.0)
        assert reference_costs["GNL COMANDADO"] == pytest.approx(45_000.0)
        assert gnl_delivered == pytest.approx(40_000.0)

    def test_stage_costs_book_gnl_at_commitment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """COPER is DECOMP's ``*COP``: stage 1 600 - 30 + 25, stage 2
        400 - 20 + 40; CTERM moves the same, so COPER - CTERM does not."""
        self._patch(monkeypatch, relgnl=_relgnl_frame())

        reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {}, gnl=True)

        assert self._stage_values(reference_sin, "COPER") == {
            1: pytest.approx(0.595),
            2: pytest.approx(0.42),
        }
        assert self._stage_values(reference_sin, "CTERM") == {
            1: pytest.approx(0.115),
            2: pytest.approx(0.12),
        }
        assert reference_costs["FOLGA RESTRICOES"] == pytest.approx(738_000.0)

    def test_a_deck_without_gnl_plants_keeps_the_report_thermal_cost(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch, relgnl=_relgnl_frame())

        with dx.collect() as collected:
            reference_costs, reference_sin, gnl_delivered = _cost_frames(tmp_path, {})

        assert reference_costs["GERACAO TERMICA"] == pytest.approx(220_000.0)
        assert {"TERMICA SEM GNL", "GNL COMANDADO"}.isdisjoint(reference_costs)
        assert gnl_delivered is None
        assert self._stage_values(reference_sin, "COPER") == {
            1: pytest.approx(0.6),
            2: pytest.approx(0.4),
        }
        assert collected == []

    def test_a_missing_gnl_report_keeps_the_report_thermal_cost(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        with dx.collect() as collected:
            reference_costs, reference_sin, gnl_delivered = _cost_frames(
                tmp_path, {}, gnl=True
            )

        assert reference_costs["GERACAO TERMICA"] == pytest.approx(220_000.0)
        assert gnl_delivered is None
        assert self._stage_values(reference_sin, "CTERM") == {
            1: pytest.approx(0.12),
            2: pytest.approx(0.1),
        }
        [note] = collected
        assert note.code == "report-file-missing"
        assert note.title == "relgnl.rvN not found"
        assert "priced when it is delivered" in note.summary


class TestScenarioProbabilities:
    """`_scenario_probabilities` -- the ``(estagio, cenario, probabilidade)``
    lookup `_scenario_mean` consumes, built by unioning `read_relato_costs`
    (deterministic weeks) with `read_relato2_costs` (the real, unequal fan-
    stage opening probabilities), relato2 authoritative for any stage it
    covers."""

    def test_unions_relato_and_relato2(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_a, **_k: _relato_costs_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_a, **_k: _relato2_costs_frame(),
        )

        result = _scenario_probabilities(tmp_path)

        rows = {
            (int(r["estagio"]), int(r["cenario"])): r["probabilidade"]
            for r in result.iter_rows(named=True)
        }
        assert rows == {
            (1, 1): pytest.approx(0.5),
            (1, 2): pytest.approx(0.5),
            (2, 1): pytest.approx(0.5),
            (2, 2): pytest.approx(0.5),
            (3, 1): pytest.approx(0.6),
            (3, 2): pytest.approx(0.4),
        }

    def test_relato2_is_authoritative_for_stages_it_covers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_a, **_k: _relato_costs_with_overlapping_fan_stage(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_a, **_k: _relato2_costs_frame(),
        )

        result = _scenario_probabilities(tmp_path)

        stage_3 = {
            int(r["cenario"]): r["probabilidade"]
            for r in result.filter(pl.col("estagio") == 3).iter_rows(named=True)
        }
        # relato2's 0.6/0.4 wins -- NOT relato's (wrong) 0.9/0.1.
        assert stage_3 == {1: pytest.approx(0.6), 2: pytest.approx(0.4)}

    def test_empty_when_neither_report_is_available(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise FileNotFoundError("no relato.rvN found")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs", _boom
        )

        result = _scenario_probabilities(tmp_path)

        assert result.is_empty()

    def test_never_raises_when_relato_is_missing_but_relato2_is_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A deck with only a fan-stage report and no aggregate relato (an
        edge case, but `_scenario_probabilities` must not propagate
        `read_relato_costs`'s raise when relato2 alone already has data)."""

        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise FileNotFoundError("no relato.rvN found")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs", _boom
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_a, **_k: _relato2_costs_frame(),
        )

        result = _scenario_probabilities(tmp_path)

        assert set(result["estagio"].unique().to_list()) == {3}

    @staticmethod
    def _patch_relato2(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        relato2: str,
        sist: pl.DataFrame,
    ) -> None:
        """relato's weeks, *sist* as the operation, and a relato2 that is
        ``"absent"`` or ``"without its cost table"``."""
        if relato2 == "without its cost table":
            (tmp_path / "relato2.rv2").touch()
            monkeypatch.setattr(
                Relato,
                "read",
                staticmethod(
                    lambda _path: SimpleNamespace(relatorio_operacao_custos=None)
                ),
            )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_a, **_k: _relato_costs_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_a, **_k: sist,
        )

    @pytest.mark.parametrize(
        ("relato2", "code", "title"),
        [
            ("absent", "report-file-missing", "relato2.rvN not found"),
            (
                "without its cost table",
                "report-file-unreadable",
                "relato2.rvN could not be read",
            ),
        ],
    )
    def test_on_a_scenario_fan_an_unavailable_relato2_is_one_finding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        relato2: str,
        code: str,
        title: str,
    ) -> None:
        """Both readers of relato2's cost table share the finding; the fan
        stage is left to the unweighted mean and out of the costs."""
        fan = _dec_oper_sist_frame(
            [(1, 1, None, 1, 168.0, 0.0), (2, 1, None, 1, 528.0, 0.0)]
            + [(3, c, None, 1, 744.0, 0.0) for c in (1, 2)]
        )
        self._patch_relato2(monkeypatch, tmp_path, relato2, fan)

        with dx.collect() as collected:
            probabilities = _scenario_probabilities(tmp_path)
            _nw_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})

        assert set(probabilities["estagio"].to_list()) == {1, 2}
        assert set(reference_sin["stage"].to_list()) == {1, 2}
        assert len(collected) == 2
        [finding] = dx.finalize_diagnostics(collected)
        assert (finding.code, finding.title) == (code, title)
        assert "equal weights" in finding.summary

    @pytest.mark.parametrize("relato2", ["absent", "without its cost table"])
    def test_without_a_scenario_fan_an_unavailable_relato2_is_no_finding(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, relato2: str
    ) -> None:
        self._patch_relato2(monkeypatch, tmp_path, relato2, _no_deficit_frame())

        with dx.collect() as collected:
            _scenario_probabilities(tmp_path)
            _cost_frames(tmp_path, {})

        assert collected == []

    @pytest.mark.parametrize(
        ("error", "code", "title"),
        [
            (
                FileNotFoundError("no relato.rvN found"),
                "report-file-missing",
                "relato.rvN not found",
            ),
            (
                ValueError("relato.rv0 has no relatorio_operacao_custos table"),
                "report-file-unreadable",
                "relato.rvN could not be read",
            ),
        ],
    )
    def test_emits_the_cost_breakdown_finding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: Exception,
        code: str,
        title: str,
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise error

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs", _boom
        )

        with dx.collect() as collected:
            _scenario_probabilities(tmp_path)
            _cost_frames(tmp_path, {})

        assert len(collected) == 2
        assert [(d.code, d.title) for d in dx.finalize_diagnostics(collected)] == [
            (code, title)
        ]


def test_a_partial_relato_costs_only_the_sections_of_its_missing_tables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ``relato.rvN`` holding its convergence table but neither its cost
    nor its REE membership table: the convergence reads through, and each
    missing table is one warning shared by every reader of that table."""
    (tmp_path / "relato.rv0").touch()
    report = SimpleNamespace(
        convergencia=_relato_convergence_frame().to_pandas(),
        relatorio_operacao_custos=None,
        uhes_rees_submercados=None,
    )
    monkeypatch.setattr(Relato, "read", staticmethod(lambda _path: report))

    with dx.collect() as collected:
        reference_costs, reference_sin, _gnl = _cost_frames(tmp_path, {})
        probabilities = _scenario_probabilities(tmp_path)
        convergence = _decomp_convergence_frame(tmp_path)
        ree, _ = _ree_result_comparisons(
            (case := make_decomp_case(tmp_path, id_map=_ree_id_map())),
            case.id_map,
            tmp_path,
            tmp_path,
        )

    assert reference_costs == {}
    assert reference_sin.is_empty()
    assert probabilities.is_empty()
    assert ree == []
    assert convergence["iteration"].to_list() == [1, 2, 3]
    assert len(collected) == 3
    warnings = dx.finalize_diagnostics(collected)
    assert [(d.code, d.title) for d in warnings] == [
        ("report-file-unreadable", "relato.rvN could not be read")
    ] * 2
    assert sorted(d.summary for d in warnings) == [
        "relato.rvN could not be read, so the report leaves out DECOMP's cost "
        "breakdown and stage costs.",
        "relato.rvN could not be read, so the report leaves out the REE energy "
        "comparison.",
    ]


class TestWeightedGroupMeanCostEquivalence:
    """`_probability_weighted_stage_cost`'s weighted branch is
    now `_weighted_group_mean(frame, ["estagio"], present)` -- pin that the
    two calls agree on the exact frame `_cost_frames` builds, and that the
    kernel's zero-weight guard still governs a malformed report."""

    def test_matches_the_probability_weighted_stage_cost_wrapper(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3],
                "probabilidade": [0.6, 0.4],
                "geracao_termica": [1000.0, 500.0],
            }
        )
        via_kernel = _weighted_group_mean(frame, ["estagio"], ["geracao_termica"])
        via_wrapper = _probability_weighted_stage_cost(frame, ["geracao_termica"])

        assert via_kernel.to_dicts() == via_wrapper.to_dicts()
        # Known value from the pre-refactor formula: 0.6*1000 + 0.4*500 = 800.
        assert via_kernel["geracao_termica"].to_list() == [pytest.approx(800.0)]

    def test_zero_probability_sum_falls_back_to_the_plain_mean(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3],
                "probabilidade": [0.0, 0.0],
                "geracao_termica": [1000.0, 500.0],
            }
        )
        out = _probability_weighted_stage_cost(frame, ["geracao_termica"])
        assert out["geracao_termica"].to_list() == [pytest.approx(750.0)]


class TestUnionRelatoReports:
    """`_union_relato_reports` -- the shared union `_cost_frames`
    and `_scenario_probabilities` both delegate to."""

    def test_monthly_empty_returns_raw_unchanged(self) -> None:
        raw = _relato_costs_frame()
        assert _union_relato_reports(raw, pl.DataFrame()) is raw

    def test_raw_empty_returns_monthly_unchanged(self) -> None:
        monthly = _relato2_costs_frame()
        assert _union_relato_reports(pl.DataFrame(), monthly) is monthly

    def test_relato2_drops_the_shared_stage_from_raw(self) -> None:
        combined = _union_relato_reports(
            _relato_costs_with_overlapping_fan_stage(), _relato2_costs_frame()
        )

        stage_3 = combined.filter(pl.col("estagio") == 3)
        # relato2's 0.6/0.4 wins -- NOT relato's (wrong) 0.9/0.1 duplicate rows.
        assert len(stage_3) == 2
        assert sorted(stage_3["probabilidade"].to_list()) == [
            pytest.approx(0.4),
            pytest.approx(0.6),
        ]


def _bus_fan_stage_frame() -> pl.DataFrame:
    """One bus: a deterministic single-scenario stage (1) and a 2-scenario
    fan stage (3) -- already ``_stage_rows``-shaped (patamar-null aggregate
    rows only), matching what `read_dec_oper_sist` returns after that fold."""
    return pl.DataFrame(
        {
            "estagio": [1, 3, 3],
            "no": [1, 1, 2],
            "cenario": [1, 1, 2],
            "patamar": [None, None, None],
            "codigo_submercado": [1, 1, 1],
            "deficit_MW": [0.0, 0.0, 0.0],
            "cmo": [40.0, 100.0, 20.0],
        }
    )


class TestScenarioWeightingIntegration:
    """Integration-style: proves the real pipeline --
    `_scenario_probabilities` built from (mocked) relato/relato2 reports,
    threaded through a real ``_*_side`` fold (`_bus_side`, one of this
    module's physical-variable call sites) -- probability-weights the fan
    stage, and degrades to the unweighted mean when no
    probability source is available at all."""

    def _bus_codes(self) -> dict[int, int]:
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",))
        return {code: id_map.bus_id(code) for code in id_map.bus_codes}

    def test_fan_stage_is_probability_weighted_when_a_source_is_available(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_a, **_k: _bus_fan_stage_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_a, **_k: _relato_costs_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato2_costs",
            lambda *_a, **_k: _relato2_costs_frame(),
        )

        probabilities = _scenario_probabilities(tmp_path)
        mapped, _unmapped = _bus_side(
            tmp_path, self._bus_codes(), probabilities=probabilities
        )

        cmo_by_stage = dict(zip(mapped["stage_id"].to_list(), mapped["cmo"].to_list()))
        # Fan stage (0-based stage_id 2): relato2's 0.6/0.4 weighted mean =
        # 0.6*100 + 0.4*20 = 68.0, NOT the unweighted mean(100, 20) = 60.0.
        assert cmo_by_stage[2] == pytest.approx(68.0)
        # Deterministic stage (0-based stage_id 0): unaffected.
        assert cmo_by_stage[0] == pytest.approx(40.0)

    def test_fan_stage_stays_unweighted_when_no_probability_source_exists(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A bare deck (no relato/relato2 at all) -- `_scenario_probabilities`
        degrades to empty, and `_bus_side` reproduces the exact
        unweighted-mean value on the fan stage."""
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_a, **_k: _bus_fan_stage_frame(),
        )

        probabilities = _scenario_probabilities(tmp_path)
        assert probabilities.is_empty()

        mapped, _unmapped = _bus_side(
            tmp_path, self._bus_codes(), probabilities=probabilities
        )

        cmo_by_stage = dict(zip(mapped["stage_id"].to_list(), mapped["cmo"].to_list()))
        assert cmo_by_stage[2] == pytest.approx(60.0)  # plain mean(100, 20)
        assert cmo_by_stage[0] == pytest.approx(40.0)


class TestUnionCostRows:
    """``_union_cost_rows`` -- additive union onto ``reference_sin``,
    defensive against the dataclass-default columnless ``pl.DataFrame()``."""

    def _typed(self, variable: str, value: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "reference_code": [0],
                "stage": [1],
                "variable": [variable],
                "value": [value],
            }
        )

    def test_unions_cost_rows_onto_existing_rows(self) -> None:
        earm = self._typed("EARMF", 7000.0)
        cost = self._typed("CTERM", 0.12)

        combined = _union_cost_rows(earm, cost)

        assert set(combined["variable"].to_list()) == {"EARMF", "CTERM"}

    def test_columnless_nw_sin_default_returns_cost_rows_unchanged(self) -> None:
        cost = self._typed("CTERM", 0.12)

        combined = _union_cost_rows(pl.DataFrame(), cost)

        assert combined is cost

    def test_columnless_cost_rows_returns_nw_sin_unchanged(self) -> None:
        earm = self._typed("EARMF", 7000.0)

        combined = _union_cost_rows(earm, pl.DataFrame())

        assert combined is earm


def _novomodelo_cost_breakdown_fixture() -> dict[str, float]:
    return {"thermal_cost": 200_000.0, "deficit_cost": 1_000.0}


def _novomodelo_stage_costs_fixture() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stage_id": [0, 1],
            "immediate_cost": [600_000.0, 400_000.0],
            "future_cost": [2_200_000.0, 1_200_000.0],
            "thermal_cost": [110_000.0, 95_000.0],
            "anticipated_thermal_cost": [10_000.0, 5_000.0],
            "thermal_cost_total": [120_000.0, 100_000.0],
        }
    )


class TestBuildDecompDatasetCosts:
    """Overview cost metadata (reference_costs/novomodelo_costs/reference_sin cost
    rows/novomodelo_stage_costs) filled by ``build_decomp_dataset``."""

    def _patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_aligned_frames(monkeypatch, _balance_fixture())
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_relato_costs",
            lambda *_args, **_kwargs: _relato_costs_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_args, **_kwargs: _no_deficit_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_cost_breakdown",
            lambda *_args, **_kwargs: _novomodelo_cost_breakdown_fixture(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_stage_costs",
            lambda *_args, **_kwargs: _novomodelo_stage_costs_fixture(),
        )

    def test_nw_sin_retains_earm_ena_rows_alongside_the_new_cost_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Additive union, not overwrite: the EARM/ENA rows must
        survive the cost-row union."""
        self._patch(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        variables = set(dataset.render.reference_sin["variable"].unique().to_list())
        assert {"EARMF", "ENA"} <= variables
        assert {"COPER", "CUSTO_FUTURO", "CTERM"} <= variables

    def test_nw_costs_novomodelo_costs_stage_costs_and_offset_are_populated(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert dataset.render.reference_costs["GERACAO TERMICA"] == pytest.approx(
            220_000.0
        )
        assert dataset.render.novomodelo_costs["thermal_cost"] == pytest.approx(
            200_000.0
        )
        stage_costs = dataset.render.novomodelo_stage_costs
        assert isinstance(stage_costs, pl.DataFrame)
        assert not stage_costs.is_empty()
        assert dataset.render.reference_offset == 1

    def test_a_gnl_deck_carries_both_models_delivered_gnl(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)
        results = "novomodelo_bridge.comparators.decomp.results"
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.converters.anticipated.is_gnl_enabled",
            lambda _dadgnl: True,
        )
        monkeypatch.setattr(
            f"{results}.read_dec_oper_gnl", lambda *_: _dec_oper_gnl_frame()
        )
        monkeypatch.setattr(
            f"{results}.read_relgnl_operation", lambda *_: _relgnl_frame()
        )
        monkeypatch.setattr(
            f"{results}.novomodelo_readers.read_novomodelo_gnl_delivered_cost",
            lambda *_: 48_000.0,
        )

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert dataset.render.gnl_delivered == {
            "reference": pytest.approx(50_000.0),
            "novomodelo": pytest.approx(48_000.0),
        }
        assert dataset.render.reference_costs["TERMICA SEM GNL"] == pytest.approx(
            170_000.0
        )
        html = build_comparison_report(dataset)
        assert "GNL delivered in the study" in html
        assert "GNL committed in study" in html

    def test_a_deck_without_gnl_has_no_delivered_gnl(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert dataset.render.gnl_delivered == {}
        assert "GNL delivered in the study" not in build_comparison_report(dataset)

    def test_overview_cost_sections_render_non_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)
        html = build_comparison_report(dataset)

        assert "Cost Breakdown" in html
        assert "Per-Stage Cost" in html
        assert "No cost data available." not in html
        assert "NEWAVE Thermal Cost" in html
        assert "Novomodelo Thermal Cost" in html
        assert "Plotly.newPlot" in html

    def test_the_mini_deck_deficit_is_priced_from_its_cd_curves(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        decomp_mini_deck: Path,
    ) -> None:
        """Subsystem 1's first curve is 1 % of its 51259.0 MW load in stage 1,
        block 1: 512.59 MW at the first cost, the other 87.41 MW at the last."""
        results = "novomodelo_bridge.comparators.decomp.results"
        monkeypatch.setattr(
            f"{results}.read_relato_costs", lambda *_a, **_k: _relato_costs_frame()
        )
        monkeypatch.setattr(
            f"{results}.read_dec_oper_sist",
            lambda *_a, **_k: _dec_oper_sist_frame([(1, 1, 1, 1, 10.0, 600.0)]),
        )
        monkeypatch.setattr(
            f"{results}.novomodelo_readers.read_novomodelo_cost_breakdown",
            lambda *_a, **_k: _novomodelo_cost_breakdown_fixture(),
        )
        monkeypatch.setattr(
            f"{results}.novomodelo_readers.read_novomodelo_stage_costs",
            lambda *_a, **_k: _novomodelo_stage_costs_fixture(),
        )

        fields = _overview_cost_fields(
            (case := DecompCase.from_directory(decomp_mini_deck)),
            case.id_map,
            decomp_mini_deck,
            tmp_path,
            pl.DataFrame(),
        )

        assert fields["reference_costs"]["DEFICIT"] == pytest.approx(
            14_248_733.221, rel=1e-9
        )

    def test_a_deck_the_cd_reader_refuses_stops_the_build(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)
        refusal = UnsupportedSourceError(
            "refused", path="dadger.rvN", field="CD estagio"
        )

        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise refusal

        monkeypatch.setattr(
            "novomodelo_bridge.decomp.converters.network.deficit_curves", _refuse
        )

        with pytest.raises(UnsupportedSourceError) as raised:
            build_decomp_dataset(tmp_path, tmp_path)

        assert raised.value is refusal
