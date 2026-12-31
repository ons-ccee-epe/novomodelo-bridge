"""Tests for ``comparators.decomp.operating_points``.

The case is the committed DECOMP mini-deck. The source model's planes, fit
windows and deviation table are the real-format excerpts under
``tests/fixtures/decomp_results/`` (trimmed from a March 2026 weekly run whose
plant data the mini-deck carries). Both models' per-block operation is
synthetic, the source model's placed at the excerpt's printed operating points.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    align_by_code,
)
from novomodelo_bridge.comparators.decomp.operating_points import (
    _plant_hydraulics,
    _source_points,
    compare_operating_points,
)
from novomodelo_bridge.comparators.decomp.readers import (
    read_avl_cortesfpha,
    read_dec_desvfpha,
)
from novomodelo_bridge.comparators.decomp.results import _bus_side, _hydro_side
from novomodelo_bridge.comparators.operating_points import (
    SourceProductionModel,
    StagePhysics,
    evaluate_points,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.pandas_utils import as_float, as_frame
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.cadastro import (
    build_effective_cadastro,
    effective_storage_range,
)

_EXCERPT = Path(__file__).resolve().parents[1] / "fixtures" / "decomp_results"
_MODULE = "novomodelo_bridge.comparators.decomp.operating_points"
_HOURS = (30.0, 74.0, 64.0)
_CAMARGOS, _ITUTINGA = 1, 2
_PIMENTAL, _BELO_MONTE = 314, 288
_FPHA_REPORTS = ("avl_cortesfpha_dec.rv2", "eco_fpha_.rv2", "dec_desvfpha.rv2")


@dataclasses.dataclass
class _Runs:
    usih: pl.DataFrame
    sist: pl.DataFrame
    novomodelo: pl.DataFrame
    prices: pl.DataFrame
    novomodelo_planes: pl.DataFrame | None
    hydro_ids: tuple[int, ...]


def _source_block(
    code: int,
    *,
    estagio: int = 1,
    cenario: int = 1,
    patamar: int,
    v_useful: float,
    q: float,
    gh: float,
    s: float = 0.0,
    submarket: str = "SE",
) -> dict[str, object]:
    return {
        "codigo_usina": code,
        "estagio": estagio,
        "cenario": cenario,
        "patamar": patamar,
        "duracao": _HOURS[patamar - 1],
        "nome_submercado": submarket,
        "volume_util_inicial_hm3": v_useful,
        "volume_util_final_hm3": v_useful,
        "vazao_turbinada_m3s": q,
        "vazao_vertida_m3s": s,
        "vazao_defluente_m3s": q + s,
        "geracao_MW": gh,
        "vazao_incremental_m3s": None,
    }


def _source_stage(
    code: int, *, estagio: int = 1, cenario: int = 1, incremental: float = 0.0
) -> dict[str, object]:
    """The per-stage aggregate row the source model prints next to its blocks."""
    return {
        "codigo_usina": code,
        "estagio": estagio,
        "cenario": cenario,
        "patamar": None,
        "duracao": sum(_HOURS),
        "nome_submercado": None,
        "volume_util_inicial_hm3": None,
        "volume_util_final_hm3": None,
        "vazao_turbinada_m3s": None,
        "vazao_vertida_m3s": None,
        "vazao_defluente_m3s": None,
        "geracao_MW": None,
        "vazao_incremental_m3s": incremental,
    }


def _sist(
    *, submarket: str = "SE", stages: dict[int, tuple[int, ...]] | None = None
) -> pl.DataFrame:
    stages = {1: (1,)} if stages is None else stages
    return pl.DataFrame(
        [
            {
                "estagio": estagio,
                "cenario": cenario,
                "patamar": patamar,
                "nome_submercado": submarket,
                "cmo": 100.0,
            }
            for estagio, cenarios in stages.items()
            for cenario in cenarios
            for patamar in (1, 2, 3)
        ]
    )


def _novomodelo_block(
    hydro_id: int,
    *,
    stage: int = 0,
    scenario: int = 0,
    block: int,
    storage: tuple[float, float],
    q: float,
    gh: float,
    s: float = 0.0,
) -> dict[str, object]:
    return {
        "scenario_id": scenario,
        "stage_id": stage,
        "block_id": block,
        "hydro_id": hydro_id,
        "hours": _HOURS[block],
        "turbined_m3s": q,
        "spillage_m3s": s,
        "outflow_m3s": q + s,
        "incremental_inflow_m3s": 0.0,
        "storage_initial_hm3": storage[0],
        "storage_final_hm3": storage[1],
        "generation_mw": gh,
        "water_value_per_hm3": 50.0,
        "accumulated_productivity_mw_per_m3s": 0.5,
    }


def _prices(
    *, stages: dict[int, tuple[int, ...]] | None = None, bus: int = 0
) -> pl.DataFrame:
    stages = {0: (0,)} if stages is None else stages
    return pl.DataFrame(
        [
            {
                "scenario_id": scenario,
                "stage_id": stage,
                "block_id": block,
                "bus_id": bus,
                "spot_price": 100.0,
            }
            for stage, scenarios in stages.items()
            for scenario in scenarios
            for block in (0, 1, 2)
        ]
    )


def _novomodelo_planes(hydro_id: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "hydro_id": [hydro_id, hydro_id],
            "stage_id": [0, 0],
            "gamma_0": [-10.0, -8.0],
            "gamma_v": [0.02, 0.022],
            "gamma_q": [0.215, 0.197],
            "gamma_s": [-0.004, -0.005],
            "kappa": [1.0, 1.0],
        }
    )


def _camargos_runs(case: DecompCase) -> _Runs:
    """Camargos and Itutinga, its downstream plant, at the printed points of
    stage 1, the source model generating its printed FPHA."""
    eff, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    printed = read_dec_desvfpha(_EXCERPT)
    blocks = [
        _source_block(
            code,
            patamar=patamar,
            v_useful=v - effective_storage_range(eff, code, 0)[0],
            q=q,
            gh=gh,
        )
        for code, patamar, v, q, gh in printed.select(
            "codigo_usina",
            "patamar",
            "volume_total_hm3",
            "vazao_turbinada_m3s",
            "geracao_hidraulica_fpha",
        ).iter_rows()
    ]
    stages = [_source_stage(code) for code in (_CAMARGOS, _ITUTINGA)]
    camargos, itutinga = (case.id_map.hydro_id(c) for c in (_CAMARGOS, _ITUTINGA))
    novomodelo = [
        _novomodelo_block(camargos, block=b, storage=(700.0, 690.0), q=150.0, gh=34.0)
        for b in range(3)
    ] + [
        _novomodelo_block(itutinga, block=b, storage=(10.64, 10.64), q=200.0, gh=47.0)
        for b in range(3)
    ]
    return _Runs(
        usih=pl.DataFrame(blocks + stages),
        sist=_sist(),
        novomodelo=pl.DataFrame(novomodelo),
        prices=_prices(),
        novomodelo_planes=_novomodelo_planes(camargos),
        hydro_ids=(camargos, itutinga),
    )


def _compare(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: DecompCase,
    runs: _Runs,
    fit_config: dict[str, list[float]] | None = None,
    *,
    hydros: Alignment | None = None,
    without: str | None = None,
    emptied: str | None = None,
):
    decomp_dir = tmp_path / "decomp"
    decomp_dir.mkdir(exist_ok=True)
    for name in _FPHA_REPORTS:
        if name == emptied:
            (decomp_dir / name).touch()
        elif name != without:
            shutil.copy(_EXCERPT / name, decomp_dir / name)
    monkeypatch.setattr(f"{_MODULE}.read_dec_oper_usih", lambda _d: runs.usih)
    monkeypatch.setattr(f"{_MODULE}.read_dec_oper_sist", lambda _d: runs.sist)
    readers = f"{_MODULE}.novomodelo_readers"
    patches = {
        "read_novomodelo_hydro_block_operation": runs.novomodelo,
        "read_novomodelo_bus_block_prices": runs.prices,
        "read_novomodelo_hydro_bus_labels": {h: frozenset({0}) for h in runs.hydro_ids},
        "read_novomodelo_fpha_planes": runs.novomodelo_planes,
        "read_novomodelo_hydros": [],
        "read_novomodelo_fpha_fit_config": pl.DataFrame(
            {
                "hydro_id": [runs.hydro_ids[0]],
                "stage_id": [0],
                "volume_min_hm3": [600.0],
                "volume_max_hm3": [792.0],
                "spillage_fit_max_m3s": [50.0],
                "turbined_fit_max_m3s": [None],
            }
            | (fit_config or {}),
            schema_overrides={"turbined_fit_max_m3s": pl.Float64},
        ),
        "read_novomodelo_hydro_metadata": {
            h: {
                "min_storage_hm3": 600.0,
                "max_storage_hm3": 792.0,
                "max_turbined_m3s": 220.0,
            }
            for h in runs.hydro_ids
        },
        "read_novomodelo_hydro_per_stage_bounds": pl.DataFrame(
            {
                "entity_id": [runs.hydro_ids[0]],
                "stage_id": [0],
                "max_turbined_m3s": [180.0],
            }
        ),
    }
    for name, value in patches.items():
        monkeypatch.setattr(f"{readers}.{name}", lambda _d, value=value: value)
    return compare_operating_points(
        decomp_dir,
        case,
        _hydros(runs.hydro_ids) if hydros is None else hydros,
        tmp_path / "novomodelo",
        pl.DataFrame(),
    )


def _hydros(
    reference: tuple[int, ...], compared: tuple[int, ...] | None = None
) -> Alignment:
    compared = reference if compared is None else compared
    return align_by_code(
        "hydro",
        [CodedEntity(code, f"P{code}") for code in reference],
        [CodedEntity(code, f"P{code}") for code in compared],
    )


_Q_PIMENTAL, _S_PIMENTAL, _Q_BELO_MONTE = 200.0, 3000.0, 10000.0


def _belo_monte_runs(case: DecompCase, aggregates: list[dict[str, object]]) -> _Runs:
    """Belo Monte and Pimental over stage 1, the source model's per-stage
    *aggregates* beside its blocks."""
    pimental, belo_monte = (case.id_map.hydro_id(c) for c in (_PIMENTAL, _BELO_MONTE))
    blocks = [
        _source_block(code, patamar=p, v_useful=0.0, q=q, s=s, gh=gh, submarket="N")
        for p in (1, 2, 3)
        for code, q, s, gh in (
            (_PIMENTAL, _Q_PIMENTAL, _S_PIMENTAL, 10.0),
            (_BELO_MONTE, _Q_BELO_MONTE, 0.0, 9000.0),
        )
    ]
    novomodelo = [
        _novomodelo_block(h, block=b, storage=(2276.29, 2276.29), q=q, gh=gh)
        for b in range(3)
        for h, q, gh in ((pimental, 200.0, 10.0), (belo_monte, 9000.0, 8000.0))
    ]
    return _Runs(
        usih=pl.DataFrame(blocks + aggregates),
        sist=_sist(submarket="N"),
        novomodelo=pl.DataFrame(novomodelo),
        prices=_prices(),
        novomodelo_planes=_novomodelo_planes(belo_monte),
        hydro_ids=(belo_monte, pimental),
    )


def _belo_monte_planes(
    monkeypatch: pytest.MonkeyPatch, lateral_coefficient: float
) -> None:
    monkeypatch.setattr(
        f"{_MODULE}.read_avl_cortesfpha",
        lambda _d: pl.DataFrame(
            {
                "codigo_usina": [_BELO_MONTE],
                "estagio": [1],
                "fator_correcao": [1.0],
                "rhs": [0.0],
                "coeficiente_volume_util": [0.0],
                "coeficiente_vazao_turbinada": [0.9],
                "coeficiente_vazao_vertida": [0.0],
                "coeficiente_vazao_lateral": [lateral_coefficient],
            }
        ),
    )


def _report_findings(collected: list[dx.Diagnostic]) -> list[tuple[str, str]]:
    return [
        (d.code, d.title) for d in collected if d.category == dx.REPORT_FILES_CATEGORY
    ]


def _with_cmo(sist: pl.DataFrame, **match: int) -> pl.DataFrame:
    """*sist* with a zero CMO on the rows matching every ``column=value``."""
    hit = pl.all_horizontal(pl.col(k) == v for k, v in match.items())
    return sist.with_columns(
        pl.when(hit).then(0.0).otherwise(pl.col("cmo")).alias("cmo")
    )


class TestComparisonInputs:
    def test_no_source_block_operation_is_no_comparison(
        self, decomp_mini_case: DecompCase, tmp_path: Path
    ) -> None:
        assert (
            compare_operating_points(
                tmp_path,
                decomp_mini_case,
                _hydros(()),
                tmp_path,
                pl.DataFrame(),
            )
            is None
        )

    def test_without_novomodelo_planes_only_the_fpha_frames_are_empty(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = dataclasses.replace(
            _camargos_runs(decomp_mini_case), novomodelo_planes=None
        )

        result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        for frame in (result.split, result.fit_inputs, result.slices, result.metrics):
            assert frame.is_empty()
        assert not result.tie_share.is_empty()
        assert not result.masked_hydro.is_empty()


class TestUnavailableSourceReports:
    """A missing or unreadable DECOMP report costs what it feeds, after the
    finding every other reader of that file shares."""

    @pytest.mark.parametrize(
        ("present", "file_name", "results_side"),
        [
            (None, "dec_oper_usih.csv", _hydro_side),
            ("read_dec_oper_usih", "dec_oper_sist.csv", _bus_side),
        ],
    )
    def test_a_missing_operation_table_is_the_results_note(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        present: str | None,
        file_name: str,
        results_side: Callable[[Path, dict[int, int]], object],
    ) -> None:
        if present is not None:
            usih = _camargos_runs(decomp_mini_case).usih
            monkeypatch.setattr(f"{_MODULE}.{present}", lambda _d: usih)

        with dx.collect() as collected:
            result = compare_operating_points(
                tmp_path,
                decomp_mini_case,
                _hydros(()),
                tmp_path,
                pl.DataFrame(),
            )
            results_side(tmp_path, {})

        assert result is None
        assert len(collected) == 2
        assert _report_findings(dx.finalize_diagnostics(collected)) == [
            ("report-file-missing", f"{file_name} not found")
        ]

    def test_an_unreadable_operation_table_is_a_warning(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _boom(_d: Path) -> pl.DataFrame:
            raise ValueError("dec_oper_usih.csv parsed empty")

        monkeypatch.setattr(f"{_MODULE}.read_dec_oper_usih", _boom)

        with dx.collect() as collected:
            result = compare_operating_points(
                tmp_path,
                decomp_mini_case,
                _hydros(()),
                tmp_path,
                pl.DataFrame(),
            )

        assert result is None
        assert _report_findings(collected) == [
            ("report-file-unreadable", "dec_oper_usih.csv could not be read")
        ]

    @pytest.mark.parametrize("report", _FPHA_REPORTS)
    def test_an_absent_fpha_report_is_no_finding(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        report: str,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)

        with dx.collect() as collected:
            result = _compare(
                monkeypatch, tmp_path, decomp_mini_case, runs, without=report
            )

        assert result is not None
        assert _report_findings(collected) == []

    @pytest.mark.parametrize(
        ("report", "file_name", "effect"),
        [
            (
                "avl_cortesfpha_dec.rv2",
                "avl_cortesfpha_dec.rvN",
                "the comparison with DECOMP's production function",
            ),
            ("eco_fpha_.rv2", "eco_fpha_.rvN", "DECOMP's fitting windows"),
            ("dec_desvfpha.rv2", "dec_desvfpha.rvN", "DECOMP's printed deviations"),
        ],
    )
    def test_an_unreadable_fpha_report_is_a_warning(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        report: str,
        file_name: str,
        effect: str,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)

        with dx.collect() as collected:
            result = _compare(
                monkeypatch, tmp_path, decomp_mini_case, runs, emptied=report
            )

        assert result is not None
        [warning] = [d for d in collected if d.category == dx.REPORT_FILES_CATEGORY]
        assert (warning.code, warning.title) == (
            "report-file-unreadable",
            f"{file_name} could not be read",
        )
        assert effect in warning.summary

    def test_without_source_planes_only_the_fpha_frames_are_empty(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)

        result = _compare(
            monkeypatch,
            tmp_path,
            decomp_mini_case,
            runs,
            emptied="avl_cortesfpha_dec.rv2",
        )

        assert result is not None
        assert result.metrics.is_empty()
        assert not result.tie_share.is_empty()


class TestSourceModelConventions:
    """Both surfaces and the exact function at the printed operating points."""

    def test_source_outflow_leaves_out_the_diversion(
        self, decomp_mini_case: DecompCase
    ) -> None:
        eff, _ = build_effective_cadastro(
            decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
        )
        # The defluent flow 18 counts a 3 m3/s diversion above the plant.
        block = _source_block(
            _CAMARGOS, patamar=1, v_useful=100.0, q=10.0, gh=2.0, s=5.0
        ) | {"vazao_defluente_m3s": 18.0}

        points = _source_points(
            pl.DataFrame([block]), _sist(), {_CAMARGOS: 0}, eff, pl.DataFrame()
        )

        assert points["outflow_m3s"].to_list() == [15.0]

    def test_exact_function_reproduces_the_printed_fph(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch, tmp_path, decomp_mini_case, _camargos_runs(decomp_mini_case)
        )

        assert result is not None
        (check,) = result.fit_inputs["exact_check_max_mw"].to_list()
        # The printed FPH carries two decimals.
        assert check < 0.02
        printed = read_dec_desvfpha(_EXCERPT).filter(
            pl.col("codigo_usina") == _CAMARGOS
        )
        hours = pl.Series([_HOURS[p - 1] for p in printed["patamar"]])
        (row,) = result.split.iter_rows(named=True)
        assert row["rho_exact_at_source"] == pytest.approx(
            as_float((hours * printed["geracao_hidraulica_fph"]).sum())
            / as_float((hours * printed["vazao_turbinada_m3s"]).sum()),
            rel=1e-3,
        )

    def test_source_planes_reproduce_the_printed_fpha(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch, tmp_path, decomp_mini_case, _camargos_runs(decomp_mini_case)
        )

        assert result is not None
        (row,) = result.split.iter_rows(named=True)
        assert row["rho_source_planes_at_source"] == pytest.approx(
            row["rho_source"], rel=1e-3
        )

    def test_head_is_taken_at_the_downstream_plant_forebay(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch, tmp_path, decomp_mini_case, _camargos_runs(decomp_mini_case)
        )

        assert result is not None
        (row,) = result.fit_inputs.iter_rows(named=True)
        printed = read_dec_desvfpha(_EXCERPT)
        assert row["source_downstream_level_m"] == pytest.approx(
            printed.filter(pl.col("codigo_usina") == _ITUTINGA)["altura_montante"][0],
            abs=0.01,
        )
        assert row["source_forebay_m"] == pytest.approx(
            printed.filter(pl.col("codigo_usina") == _CAMARGOS)["altura_montante"][0],
            abs=0.01,
        )

    def test_lateral_flow_and_gauge_flow_reach_the_tailrace(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Belo Monte's ``VU`` routes Pimental's turbined and spilled flow into
        its tailrace and its ``VA`` adds a share of Pimental's incremental
        inflow; the planes see only the ``VU`` part."""
        case = decomp_mini_case
        incremental = 500.0
        runs = _belo_monte_runs(
            case,
            [
                _source_stage(_PIMENTAL, incremental=incremental),
                _source_stage(_BELO_MONTE),
            ],
        )
        lateral_coefficient = 0.01
        _belo_monte_planes(monkeypatch, lateral_coefficient)

        result = _compare(monkeypatch, tmp_path, case, runs)

        assert result is not None
        va = as_frame(case.dadger.va(df=True))
        assert va is not None
        (factor,) = va.loc[
            va["codigo_usina_influenciada"] == _BELO_MONTE, "fator_impacto_incremental"
        ]
        (row,) = result.fit_inputs.iter_rows(named=True)
        assert row["source_lateral_m3s"] == pytest.approx(
            _Q_PIMENTAL + _S_PIMENTAL + factor * incremental
        )
        (split,) = result.split.iter_rows(named=True)
        assert split["rho_source_planes_at_source"] == pytest.approx(
            0.9 + lateral_coefficient * (_Q_PIMENTAL + _S_PIMENTAL) / _Q_BELO_MONTE
        )

    def test_a_mapped_plant_without_incremental_rows_is_logged_and_adds_nothing(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        runs = _belo_monte_runs(decomp_mini_case, [_source_stage(_BELO_MONTE)])
        _belo_monte_planes(monkeypatch, 0.01)

        with caplog.at_level(logging.DEBUG, logger=_MODULE):
            result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        missing = [
            r for r in caplog.records if "has no incremental inflow" in r.getMessage()
        ]
        (summary,) = [r for r in missing if r.levelno == logging.INFO]
        assert "at 3 source points in all (plant pairs: 1)" in summary.getMessage()
        (detail,) = [r for r in missing if r.levelno == logging.DEBUG]
        assert detail.getMessage() == (
            f"VA register of plant {_BELO_MONTE}: plant {_PIMENTAL} has no "
            "incremental inflow at 3 source points."
        )
        (row,) = result.fit_inputs.iter_rows(named=True)
        assert row["source_lateral_m3s"] == pytest.approx(_Q_PIMENTAL + _S_PIMENTAL)

    def test_gauge_flow_is_the_mapped_plants_incremental_of_the_same_stage(
        self, decomp_mini_case: DecompCase
    ) -> None:
        case = decomp_mini_case
        eff, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
        incremental = {1: 500.0, 2: 800.0}
        blocks = [
            _source_block(
                code,
                estagio=estagio,
                patamar=p,
                v_useful=0.0,
                q=q,
                s=s,
                gh=gh,
                submarket="N",
            )
            for estagio in incremental
            for p in (1, 2, 3)
            for code, q, s, gh in (
                (_PIMENTAL, 200.0, 3000.0, 10.0),
                (_BELO_MONTE, 10000.0, 0.0, 9000.0),
            )
        ]
        stages = [
            _source_stage(code, estagio=estagio, incremental=value)
            for estagio, value in incremental.items()
            for code in (_PIMENTAL, _BELO_MONTE)
        ]
        points = _source_points(
            pl.DataFrame(blocks + stages),
            _sist(submarket="N", stages={1: (1,), 2: (1,)}),
            {
                code: case.id_map.hydro_id(code)
                for code in case.id_map.operated_hydro_codes
            },
            eff,
            pl.DataFrame(),
        )
        hydraulics, links, gauge_links = _plant_hydraulics(
            case, case.id_map, {_BELO_MONTE}, eff
        )
        model = SourceProductionModel(
            planes={},
            windows={},
            hydraulics=hydraulics,
            physics={
                (_BELO_MONTE, stage): StagePhysics(
                    cota=tuple(eff.cota_polynomial(_BELO_MONTE, stage)),
                    rho_esp=eff.value(_BELO_MONTE, "produtibilidade_especifica", stage),
                    losses=eff.value(_BELO_MONTE, "perdas", stage),
                    max_generation_mw=math.inf,
                )
                for stage in (0, 1)
            },
            downstream={(_BELO_MONTE, stage): None for stage in (0, 1)},
            cota=eff.cota_polynomial,
            links=links,
            gauge_links=gauge_links,
        )

        evaluated = evaluate_points(points, model)

        assert gauge_links.rows() == [(_BELO_MONTE, _PIMENTAL, 0.07)]
        assert {
            stage: set(group["gauge_m3s"])
            for (stage,), group in evaluated.partition_by("stage", as_dict=True).items()
        } == {0: {0.07 * 500.0}, 1: {0.07 * 800.0}}

    def test_gauges_without_a_single_operated_plant_are_one_info_line(
        self,
        decomp_mini_case: DecompCase,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        case = decomp_mini_case
        eff, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
        unmapped = pd.DataFrame(
            {
                "codigo_posto_influenciador": [9001, 9002],
                "codigo_usina_influenciada": [_BELO_MONTE, _BELO_MONTE],
                "fator_impacto_incremental": [0.07, 0.05],
            }
        )
        monkeypatch.setattr(
            f"{_MODULE}.as_frame",
            lambda result: (
                unmapped
                if "codigo_posto_influenciador" in getattr(result, "columns", ())
                else as_frame(result)
            ),
        )

        with caplog.at_level(logging.DEBUG, logger=_MODULE):
            _, _, gauge_links = _plant_hydraulics(case, case.id_map, {_BELO_MONTE}, eff)

        assert gauge_links.is_empty()
        records = [
            r for r in caplog.records if "no single operated plant" in r.getMessage()
        ]
        (summary,) = [r for r in records if r.levelno == logging.INFO]
        assert summary.getMessage().startswith(
            "VA registers with no single operated plant on their gauge: 2;"
        )
        assert [r.getMessage() for r in records if r.levelno == logging.DEBUG] == [
            f"VA register of plant {_BELO_MONTE}: no single operated plant on gauge {g}."
            for g in (9001, 9002)
        ]


class TestFitInputsAndSlices:
    def test_fit_inputs_report_both_windows_and_limits(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch, tmp_path, decomp_mini_case, _camargos_runs(decomp_mini_case)
        )

        assert result is not None
        (row,) = result.fit_inputs.iter_rows(named=True)
        assert (row["source_v_min_hm3"], row["source_v_max_hm3"]) == (631.6, 792.0)
        assert row["source_q_max_m3s"] == 217.2
        assert row["source_grid"] == "5 × 5"
        assert (row["novomodelo_v_min_hm3"], row["novomodelo_v_max_hm3"]) == (
            600.0,
            792.0,
        )
        assert row["novomodelo_spill_fit_max_m3s"] == 50.0
        assert row["novomodelo_q_max_m3s"] == 220.0
        assert row["novomodelo_q_stage_max_m3s"] == 180.0
        assert row["n_planes_source"] == read_avl_cortesfpha(_EXCERPT).height
        assert row["n_planes_novomodelo"] == 2
        assert row["novomodelo_v_hm3"] == pytest.approx(695.0)
        assert row["novomodelo_q_m3s"] == pytest.approx(150.0)

    def test_fit_inputs_report_the_configured_turbined_fit_range(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch,
            tmp_path,
            decomp_mini_case,
            _camargos_runs(decomp_mini_case),
            fit_config={"turbined_fit_max_m3s": [205.0]},
        )

        assert result is not None
        (row,) = result.fit_inputs.iter_rows(named=True)
        assert row["novomodelo_q_max_m3s"] == 205.0
        assert row["novomodelo_q_stage_max_m3s"] == 180.0

    def test_slices_sweep_turbined_flow_up_to_the_widest_limit(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = _compare(
            monkeypatch, tmp_path, decomp_mini_case, _camargos_runs(decomp_mini_case)
        )

        assert result is not None
        curves = result.slices.group_by("curve").agg(
            pl.len().alias("n"), pl.col("q_m3s").max().alias("q_top")
        )
        assert set(curves["curve"]) == {
            "source_planes",
            "novomodelo_planes",
            "exact",
            "novomodelo_planes_own",
        }
        assert curves["n"].n_unique() == 1
        assert curves["q_top"].to_list() == [220.0] * 4
        (mean_v,) = result.fit_inputs["source_v_hm3"].to_list()
        top = result.slices.filter(
            (pl.col("curve") == "novomodelo_planes") & (pl.col("q_m3s") == 220.0)
        )["gh_mw"][0]
        assert top == pytest.approx(
            min(
                -10.0 + 0.02 * mean_v + 0.215 * 220.0,
                -8.0 + 0.022 * mean_v + 0.197 * 220.0,
            )
        )


class TestTies:
    def test_a_zero_cmo_block_is_a_tie_on_both_models(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)
        runs = dataclasses.replace(runs, sist=_with_cmo(runs.sist, patamar=3))

        result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        (share,) = result.tie_share.iter_rows(named=True)
        assert share["source_tie_share"] == pytest.approx(_HOURS[2] / sum(_HOURS))
        assert share["novomodelo_tie_share"] == pytest.approx(_HOURS[2] / sum(_HOURS))
        (split,) = result.split.iter_rows(named=True)
        assert split["tie_share"] == pytest.approx(_HOURS[2] / sum(_HOURS))
        # The two untied blocks turbine the same printed flow.
        assert split["q_source_m3s"] == pytest.approx(162.83)
        camargos = decomp_mini_case.id_map.hydro_id(_CAMARGOS)
        masked = result.masked_hydro.filter(
            (pl.col("novomodelo_id") == camargos)
            & (pl.col("variable") == "turbined_m3s")
        )
        assert masked["newave_value"].to_list() == [pytest.approx(162.83)]

    def test_zero_water_value_or_spot_price_is_a_novomodelo_tie(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Camargos's water value is zero in block 0 and every plant's bus
        price is zero in block 1."""
        runs = _camargos_runs(decomp_mini_case)
        camargos = runs.hydro_ids[0]
        novomodelo = runs.novomodelo.with_columns(
            pl.when((pl.col("hydro_id") == camargos) & (pl.col("block_id") == 0))
            .then(0.0)
            .otherwise(pl.col("water_value_per_hm3"))
            .alias("water_value_per_hm3")
        )
        prices = runs.prices.with_columns(
            pl.when(pl.col("block_id") == 1)
            .then(0.0)
            .otherwise(pl.col("spot_price"))
            .alias("spot_price")
        )
        runs = dataclasses.replace(runs, novomodelo=novomodelo, prices=prices)

        result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        tied = _HOURS[0] + 2 * _HOURS[1]
        (share,) = result.tie_share.iter_rows(named=True)
        assert share["novomodelo_tie_share"] == pytest.approx(tied / (2 * sum(_HOURS)))
        assert share["source_tie_share"] == pytest.approx(tied / (2 * sum(_HOURS)))

    def test_a_single_source_node_ties_every_novomodelo_scenario(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)
        second = runs.novomodelo.with_columns(
            pl.lit(1, dtype=pl.Int64).alias("scenario_id")
        )
        runs = dataclasses.replace(
            runs,
            sist=_with_cmo(runs.sist, patamar=1),
            novomodelo=pl.concat([runs.novomodelo, second]),
            prices=_prices(stages={0: (0, 1)}),
        )

        result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        (share,) = result.tie_share.iter_rows(named=True)
        assert share["novomodelo_tie_share"] == pytest.approx(_HOURS[0] / sum(_HOURS))

    def test_equal_scenario_counts_pair_in_order(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Stage 2 has source scenarios 2 and 3 and Novomodelo scenarios 0 and 1;
        a zero CMO in scenario 3 ties Novomodelo's scenario 1 only."""
        runs = _camargos_runs(decomp_mini_case)
        stage_two = [
            {**r, "estagio": 2, "cenario": cenario}
            for cenario in (2, 3)
            for r in runs.usih.to_dicts()
        ]
        novomodelo_two = [
            {**r, "stage_id": 1, "scenario_id": scenario}
            for scenario in (0, 1)
            for r in runs.novomodelo.to_dicts()
        ]
        runs = dataclasses.replace(
            runs,
            usih=pl.concat([runs.usih, pl.DataFrame(stage_two)]),
            sist=_with_cmo(_sist(stages={1: (1,), 2: (2, 3)}), estagio=2, cenario=3),
            novomodelo=pl.concat([runs.novomodelo, pl.DataFrame(novomodelo_two)]),
            prices=_prices(stages={0: (0,), 1: (0, 1)}),
        )

        result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        shares = dict(
            result.tie_share.select("stage", "novomodelo_tie_share").iter_rows()
        )
        assert shares == {0: 0.0, 1: pytest.approx(0.5)}

    def test_a_scenario_count_mismatch_flags_each_model_on_its_own_prices(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)
        stage_two = [
            {**r, "estagio": 2, "cenario": cenario}
            for cenario in (2, 3)
            for r in runs.usih.to_dicts()
        ]
        novomodelo_two = [
            {**r, "stage_id": 1, "scenario_id": scenario}
            for scenario in (0, 1, 2)
            for r in runs.novomodelo.to_dicts()
        ]
        runs = dataclasses.replace(
            runs,
            usih=pl.concat([runs.usih, pl.DataFrame(stage_two)]),
            sist=_with_cmo(_sist(stages={1: (1,), 2: (2, 3)}), estagio=2),
            novomodelo=pl.concat([runs.novomodelo, pl.DataFrame(novomodelo_two)]),
            prices=_prices(stages={0: (0,), 1: (0, 1, 2)}),
        )

        with caplog.at_level(
            logging.INFO, logger="novomodelo_bridge.comparators.operating_points"
        ):
            result = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)

        assert result is not None
        assert (
            "Stage 2: 2 source-model scenarios against 3 Novomodelo scenarios"
            in caplog.text
        )
        shares = {
            stage: (source, novomodelo)
            for stage, source, novomodelo in result.tie_share.iter_rows()
        }
        assert shares[1] == (pytest.approx(1.0), pytest.approx(0.0))


class TestConvertedOnlyHydros:
    def test_blocks_of_a_hydro_the_source_does_not_operate_change_nothing(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dormant = 260
        assert dormant in decomp_mini_case.id_map.dormant_hydro_codes
        runs = _camargos_runs(decomp_mini_case)
        idle = decomp_mini_case.id_map.hydro_id(dormant)
        idle_blocks = [
            {
                **_novomodelo_block(
                    idle, block=b, storage=(100.0, 100.0), q=0.0, gh=0.0
                ),
                "water_value_per_hm3": 0.0,
            }
            for b in range(3)
        ]
        with_dormant = dataclasses.replace(
            runs, novomodelo=pl.concat([runs.novomodelo, pl.DataFrame(idle_blocks)])
        )

        base = _compare(monkeypatch, tmp_path, decomp_mini_case, runs)
        other = _compare(monkeypatch, tmp_path, decomp_mini_case, with_dormant)

        assert base is not None
        assert other is not None
        for field in dataclasses.fields(base):
            assert getattr(base, field.name).equals(getattr(other, field.name)), (
                field.name
            )


class TestPlantsOneSideHas:
    def test_a_deck_only_plant_keeps_its_own_fit_rows_and_plane_count(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)
        camargos, itutinga = runs.hydro_ids

        result = _compare(
            monkeypatch,
            tmp_path,
            decomp_mini_case,
            runs,
            hydros=_hydros((camargos, itutinga), (itutinga,)),
        )

        assert result is not None
        for frame in (result.split, result.fit_inputs, result.slices):
            assert camargos in frame["novomodelo_id"].to_list()
        lone = result.split.filter(pl.col("novomodelo_id") == camargos)
        assert lone["side"].unique().to_list() == ["reference"]
        assert lone["plant_name"].unique().to_list() == [f"P{camargos}"]
        metrics = result.metrics.filter(pl.col("novomodelo_id") == camargos)
        assert metrics["side"].unique().to_list() == ["reference"]
        assert metrics["n_planes_newave"].min() > 0
        assert metrics["n_planes_novomodelo"].null_count() == metrics.height
        for frame in (result.surface, result.spill):
            own = frame.filter(pl.col("novomodelo_id") == camargos)
            assert set(own.select("stage", "source").unique().rows()) == {(0, "newave")}
        assert camargos not in result.masked_hydro["novomodelo_id"].to_list()

    def test_a_case_only_plant_keeps_its_own_rows_beside_the_pair(
        self,
        decomp_mini_case: DecompCase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runs = _camargos_runs(decomp_mini_case)
        camargos, itutinga = runs.hydro_ids
        assert runs.novomodelo_planes is not None
        runs = dataclasses.replace(
            runs,
            novomodelo_planes=pl.concat(
                [runs.novomodelo_planes, _novomodelo_planes(itutinga)]
            ),
        )

        result = _compare(
            monkeypatch,
            tmp_path,
            decomp_mini_case,
            runs,
            hydros=_hydros((camargos,), (camargos, itutinga)),
        )

        assert result is not None
        sides = dict(result.split.select("novomodelo_id", "side").unique().iter_rows())
        assert sides == {camargos: None, itutinga: "compared"}
        lone = result.metrics.filter(pl.col("novomodelo_id") == itutinga)
        assert lone["side"].unique().to_list() == ["compared"]
        assert lone["n_planes_novomodelo"].to_list() == [2]
        for frame in (result.surface, result.spill):
            assert set(frame.select("novomodelo_id", "source").unique().rows()) == {
                (camargos, "newave"),
                (camargos, "novomodelo"),
                (itutinga, "novomodelo"),
            }
        assert itutinga not in result.masked_hydro["novomodelo_id"].to_list()
