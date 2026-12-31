"""Tests for the production-function (FPHA) comparison data layer.

Covers the two source-model readers (``read_fpha_planes`` / ``read_fpha_grid``),
the Novomodelo reader (``read_novomodelo_fpha_planes``), the envelope evaluator
(``fpha.dense_grid``), the comparison builder (``build_fpha_comparison``), and
the FPHA charts, the operating-point views among them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators.analyze import build_fpha_comparison
from novomodelo_bridge.comparators.code_alignment import Side
from novomodelo_bridge.comparators.fpha import FPHA_METRICS_SCHEMA, dense_grid
from novomodelo_bridge.comparators.newave.readers import (
    read_fpha_grid,
    read_fpha_planes,
)
from novomodelo_bridge.novomodelo.readers import read_novomodelo_fpha_planes

# --------------------------------------------------------------------------- #
# Readers — absence gate                                                       #
# --------------------------------------------------------------------------- #


def test_read_fpha_planes_returns_none_when_absent(tmp_path: Path) -> None:
    assert read_fpha_planes(tmp_path) is None


def test_read_fpha_grid_returns_none_when_absent(tmp_path: Path) -> None:
    assert read_fpha_grid(tmp_path) is None


def test_read_novomodelo_fpha_planes_returns_none_when_absent(tmp_path: Path) -> None:
    assert read_novomodelo_fpha_planes(tmp_path) is None


# --------------------------------------------------------------------------- #
# Readers — happy path (inewave patched, so no fixture file format needed)     #
# --------------------------------------------------------------------------- #


def _patch_inewave(
    monkeypatch: pytest.MonkeyPatch, attr: str, table: pd.DataFrame
) -> None:
    """Patch ``inewave.newave.<attr>`` so ``.read(path).tabela`` yields ``table``."""
    import inewave.newave

    class _Reader:
        tabela = table

    class _Fake:
        @staticmethod
        def read(_path: str) -> _Reader:
            return _Reader()

    monkeypatch.setattr(inewave.newave, attr, _Fake)


def test_read_fpha_planes_renames_and_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fpha").mkdir()
    (tmp_path / "fpha" / "fpha_cortes.csv").write_text("placeholder", encoding="utf-8")
    table = pd.DataFrame(
        {
            "codigo_usina": [4, 4],
            "periodo": [9, 9],
            "indice_corte": [1, 2],
            "fator_correcao": [1.0, 0.99],
            "rhs_energia": [0.0, 2.5],
            "coeficiente_volume_util_MW_hm3": [0.0, 0.01],
            "coeficiente_vazao_turbinada_MW_m3s": [0.36, 0.34],
            "coeficiente_vazao_vertida_MW_m3s": [-0.003, -0.009],
            "coeficiente_vazao_lateral_MW_m3s": [0.0, 0.0],
        }
    )
    _patch_inewave(monkeypatch, "FphaCortes", table)

    out = read_fpha_planes(tmp_path)
    assert out is not None
    assert out.columns == [
        "newave_code",
        "periodo",
        "plane_id",
        "fator_correcao",
        "gamma_0",
        "gamma_v",
        "gamma_q",
        "gamma_s",
        "gamma_lat",
    ]
    assert out.schema["newave_code"] == pl.Int64
    assert out.schema["gamma_q"] == pl.Float64
    assert out["gamma_0"].to_list() == [0.0, 2.5]


def test_read_fpha_grid_renames_and_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fpha").mkdir()
    (tmp_path / "fpha" / "fpha_eco.csv").write_text("placeholder", encoding="utf-8")
    table = pd.DataFrame(
        {
            "codigo_usina": [6],
            "periodo": [9],
            "nome_usina": ["FURNAS"],
            "tipo": [2],
            "conv": [1],
            "alfa": [1],
            "rems": [0],
            "numero_pontos_vazao_turbinada": [5],
            "vazao_turbinada_minima": [0.0],
            "vazao_turbinada_maxima": [1470.6],
            "numero_pontos_volume_armazenado": [5],
            "volume_armazenado_minimo": [5733.0],
            "volume_armazenado_maximo": [22950.0],
            "geracao_minima": [0.0],
            "geracao_maxima": [1216.0],
        }
    )
    _patch_inewave(monkeypatch, "FphaEco", table)

    out = read_fpha_grid(tmp_path)
    assert out is not None
    assert out["v_min_hm3"].to_list() == [5733.0]
    assert out["n_v"].to_list() == [5]
    assert out.schema["n_v"] == pl.Int64


# --------------------------------------------------------------------------- #
# Envelope evaluator                                                           #
# --------------------------------------------------------------------------- #


def test_evaluate_fpha_envelope_takes_min_over_planes() -> None:
    # Plane A: GH = q ; plane B: GH = 10 (constant). Envelope = min(q, 10).
    gamma_0 = np.array([0.0, 10.0])
    gamma_v = np.array([0.0, 0.0])
    gamma_q = np.array([1.0, 0.0])
    gamma_s = np.array([0.0, 0.0])
    mult = np.array([1.0, 1.0])
    q = np.array([5.0, 20.0])
    zeros = np.zeros_like(q)

    out = dense_grid(gamma_0, gamma_v, gamma_q, gamma_s, mult, zeros, q, zeros)
    assert out.tolist() == [5.0, 10.0]


def test_evaluate_fpha_envelope_applies_volume_offset() -> None:
    # GH = 0.1 * useful_volume, useful = v - offset. At v=110, offset=10 -> 10.0.
    out = dense_grid(
        np.array([0.0]),
        np.array([0.1]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([110.0]),
        np.array([0.0]),
        np.array([0.0]),
        volume_offset=10.0,
    )
    assert out[0] == pytest.approx(10.0)


# --------------------------------------------------------------------------- #
# Comparison builder                                                           #
# --------------------------------------------------------------------------- #


def _nw_planes(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "newave_code": pl.Int64,
            "periodo": pl.Int64,
            "plane_id": pl.Int64,
            "fator_correcao": pl.Float64,
            "gamma_0": pl.Float64,
            "gamma_v": pl.Float64,
            "gamma_q": pl.Float64,
            "gamma_s": pl.Float64,
            "gamma_lat": pl.Float64,
        },
    )


def _nw_grid(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "newave_code": pl.Int64,
            "periodo": pl.Int64,
            "v_min_hm3": pl.Float64,
            "v_max_hm3": pl.Float64,
            "n_v": pl.Int64,
            "q_min_m3s": pl.Float64,
            "q_max_m3s": pl.Float64,
            "n_q": pl.Int64,
            "gh_min_mw": pl.Float64,
            "gh_max_mw": pl.Float64,
            "tipo": pl.Int64,
        },
    )


def _cb_planes(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "hydro_id": pl.Int32,
            "stage_id": pl.Int32,
            "plane_id": pl.Int32,
            "gamma_0": pl.Float64,
            "gamma_v": pl.Float64,
            "gamma_q": pl.Float64,
            "gamma_s": pl.Float64,
            "kappa": pl.Float64,
            "valid_v_min_hm3": pl.Float64,
            "valid_v_max_hm3": pl.Float64,
            "valid_q_max_m3s": pl.Float64,
        },
    )


_METRIC_COLUMNS = [
    "novomodelo_id",
    "plant_name",
    "stage",
    "n_planes_newave",
    "n_planes_novomodelo",
    "n_v",
    "nmae",
    "bias",
    "max_abs_dev",
    "gh_max_ratio",
]


def test_build_fpha_comparison_returns_empty_when_no_planes() -> None:
    metrics, surface, spill = build_fpha_comparison(None, None, None, {}, {})
    assert metrics.is_empty()
    assert surface.is_empty()
    assert spill.is_empty()
    assert metrics.columns == _METRIC_COLUMNS
    assert surface.columns == [
        "novomodelo_id",
        "plant_name",
        "stage",
        "v_hm3",
        "q_m3s",
        "source",
        "gh_mw",
    ]
    assert spill.columns == [
        "novomodelo_id",
        "plant_name",
        "stage",
        "s_m3s",
        "source",
        "gh_mw",
    ]


def test_build_fpha_comparison_run_of_river_collapses_volume_axis() -> None:
    # Single-volume plant (n_v=1): identical planes GH = 0.5*Q on both sides.
    nw = _nw_planes(
        [
            {
                "newave_code": 10,
                "periodo": 9,
                "plane_id": 1,
                "fator_correcao": 1.0,
                "gamma_0": 0.0,
                "gamma_v": 0.0,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "gamma_lat": 0.0,
            }
        ]
    )
    grid = _nw_grid(
        [
            {
                "newave_code": 10,
                "periodo": 9,
                "v_min_hm3": 100.0,
                "v_max_hm3": 100.0,
                "n_v": 1,
                "q_min_m3s": 0.0,
                "q_max_m3s": 100.0,
                "n_q": 5,
                "gh_min_mw": 0.0,
                "gh_max_mw": 50.0,
                "tipo": 2,
            }
        ]
    )
    cb = _cb_planes(
        [
            {
                "hydro_id": 0,
                "stage_id": 0,
                "plane_id": 0,
                "gamma_0": 0.0,
                "gamma_v": 0.0,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "kappa": 1.0,
                "valid_v_min_hm3": None,
                "valid_v_max_hm3": None,
                "valid_q_max_m3s": None,
            }
        ]
    )
    metrics, surface, spill = build_fpha_comparison(nw, grid, cb, {10: 0}, {0: "ROR"})

    row = metrics.row(0, named=True)
    assert row["gh_max_ratio"] == pytest.approx(1.0)
    assert row["nmae"] == pytest.approx(0.0, abs=1e-9)
    assert row["n_v"] == 1
    # Volume axis collapses to a single point for run-of-river.
    assert surface.filter(pl.col("source") == "newave")["v_hm3"].n_unique() == 1
    assert sorted(surface["source"].unique().to_list()) == ["newave", "novomodelo"]
    assert not spill.is_empty()


def test_build_fpha_comparison_reconciles_useful_vs_absolute_volume() -> None:
    # Reservoir: source model GH = 0.1*(V-10) + 0.5*Q (useful volume);
    # the equivalent Novomodelo plane on absolute volume is -1.0 + 0.1*V + 0.5*Q.
    # If the offset handling is right, the two surfaces coincide exactly.
    nw = _nw_planes(
        [
            {
                "newave_code": 20,
                "periodo": 9,
                "plane_id": 1,
                "fator_correcao": 1.0,
                "gamma_0": 0.0,
                "gamma_v": 0.1,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "gamma_lat": 0.0,
            }
        ]
    )
    grid = _nw_grid(
        [
            {
                "newave_code": 20,
                "periodo": 9,
                "v_min_hm3": 10.0,
                "v_max_hm3": 110.0,
                "n_v": 3,
                "q_min_m3s": 0.0,
                "q_max_m3s": 100.0,
                "n_q": 5,
                "gh_min_mw": 0.0,
                "gh_max_mw": 60.0,
                "tipo": 1,
            }
        ]
    )
    cb = _cb_planes(
        [
            {
                "hydro_id": 3,
                "stage_id": 0,
                "plane_id": 0,
                "gamma_0": -1.0,
                "gamma_v": 0.1,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "kappa": 1.0,
                "valid_v_min_hm3": None,
                "valid_v_max_hm3": None,
                "valid_q_max_m3s": None,
            }
        ]
    )
    metrics, surface, _ = build_fpha_comparison(nw, grid, cb, {20: 3}, {3: "RES"})

    row = metrics.row(0, named=True)
    assert row["gh_max_ratio"] == pytest.approx(1.0)
    assert row["nmae"] == pytest.approx(0.0, abs=1e-9)
    assert row["bias"] == pytest.approx(0.0, abs=1e-9)
    # Sampled at the fitting grid: n_v=3 volumes x n_q=5 turbined points per source.
    assert surface.filter(pl.col("source") == "novomodelo").height == 15


def test_build_fpha_comparison_skips_plant_absent_on_one_side() -> None:
    nw = _nw_planes(
        [
            {
                "newave_code": 10,
                "periodo": 9,
                "plane_id": 1,
                "fator_correcao": 1.0,
                "gamma_0": 0.0,
                "gamma_v": 0.0,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "gamma_lat": 0.0,
            }
        ]
    )
    grid = _nw_grid(
        [
            {
                "newave_code": 10,
                "periodo": 9,
                "v_min_hm3": 100.0,
                "v_max_hm3": 100.0,
                "n_v": 1,
                "q_min_m3s": 0.0,
                "q_max_m3s": 100.0,
                "n_q": 5,
                "gh_min_mw": 0.0,
                "gh_max_mw": 50.0,
                "tipo": 2,
            }
        ]
    )
    # Novomodelo has a different hydro (stage 0, id 7) — no overlap with code 10 -> id 0.
    cb = _cb_planes(
        [
            {
                "hydro_id": 7,
                "stage_id": 0,
                "plane_id": 0,
                "gamma_0": 0.0,
                "gamma_v": 0.0,
                "gamma_q": 0.5,
                "gamma_s": 0.0,
                "kappa": 1.0,
                "valid_v_min_hm3": None,
                "valid_v_max_hm3": None,
                "valid_q_max_m3s": None,
            }
        ]
    )
    metrics, surface, spill = build_fpha_comparison(nw, grid, cb, {10: 0}, {0: "ROR"})
    assert metrics.is_empty()
    assert surface.is_empty()
    assert spill.is_empty()


# --------------------------------------------------------------------------- #
# Charts                                                                       #
# --------------------------------------------------------------------------- #


def _surface_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "novomodelo_id": pl.Int64,
            "plant_name": pl.Utf8,
            "stage": pl.Int64,
            "v_hm3": pl.Float64,
            "q_m3s": pl.Float64,
            "source": pl.Utf8,
            "gh_mw": pl.Float64,
        },
    )


def _spill_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "novomodelo_id": pl.Int64,
            "plant_name": pl.Utf8,
            "stage": pl.Int64,
            "s_m3s": pl.Float64,
            "source": pl.Utf8,
            "gh_mw": pl.Float64,
        },
    )


def test_fpha_metrics_table_sorts_and_tints_worst() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    metrics = pl.DataFrame(
        {
            "novomodelo_id": [0, 1],
            "plant_name": ["GOOD", "BADPLANT"],
            "stage": [0, 0],
            "n_planes_newave": [4, 11],
            "n_planes_novomodelo": [3, 6],
            "n_v": [1, 5],
            "nmae": [0.001, 0.12],
            "bias": [0.001, -0.10],
            "max_abs_dev": [0.5, 40.0],
            "gh_max_ratio": [1.0, 0.80],
        }
    )
    html = fpha_metrics_table(metrics)
    assert "fpha-table" in html
    assert "run-of-river" in html and "reservoir" in html
    # Sorted worst-NMAE first: BADPLANT (12%) before GOOD (0.1%).
    assert html.index("BADPLANT") < html.index("GOOD")
    # Worst NMAE > 5% is tinted.
    assert "#FEF3C7" in html


def _fpha_metrics(nmae: list[float]) -> pl.DataFrame:
    n = len(nmae)
    return pl.DataFrame(
        {
            "novomodelo_id": list(range(n)),
            "plant_name": [f"P{i}" for i in range(n)],
            "stage": [0] * n,
            "n_planes_newave": [4] * n,
            "n_planes_novomodelo": [4] * n,
            "n_v": [1] * n,
            "nmae": nmae,
            "bias": [0.0] * n,
            "max_abs_dev": [1.0] * n,
            "gh_max_ratio": [1.0] * n,
        }
    )


def test_fpha_metrics_table_lists_plants_beyond_the_limit_and_folds_all() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    html = fpha_metrics_table(_fpha_metrics([0.01, 0.12, 0.30]))

    shown, full = html.split('<details class="fold">')
    assert (
        "1 of 3 plants fit NEWAVE's surface within 5% NMAE at every stage; the 2 "
        "beyond it are listed below."
    ) in shown
    assert "P1" in shown and "P2" in shown and "P0" not in shown
    assert "<summary>All 3 plants</summary>" in full
    assert all(name in full for name in ("P0", "P1", "P2"))


def test_fpha_metrics_table_every_plant_within_the_limit() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    html = fpha_metrics_table(_fpha_metrics([0.01, 0.02]), reference_label="DECOMP")

    assert html.startswith(
        '<p class="fold-summary">All 2 plants fit DECOMP\'s surface within 5% '
        'NMAE at every stage.</p><details class="fold">'
    )


def test_fpha_metrics_table_no_plant_within_the_limit_is_unfolded() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    html = fpha_metrics_table(_fpha_metrics([0.10, 0.20]))

    assert "No plant fits NEWAVE's surface within 5% NMAE at every stage." in html
    assert "<details" not in html


def test_fpha_metrics_table_empty_message() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    out = fpha_metrics_table(pl.DataFrame())
    assert "No production-function (FPHA) data" in out


def test_fpha_detail_chart_reservoir_embeds_3d_surfaces() -> None:
    from novomodelo_bridge.comparators.charts import fpha_detail_chart

    # Reservoir: 2 volumes x 2 turbined points, both sources (v-major order).
    surface = _surface_frame(
        [
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 10.0,
                "q_m3s": 0.0,
                "source": "newave",
                "gh_mw": 0.0,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 10.0,
                "q_m3s": 5.0,
                "source": "newave",
                "gh_mw": 2.5,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 20.0,
                "q_m3s": 0.0,
                "source": "newave",
                "gh_mw": 1.0,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 20.0,
                "q_m3s": 5.0,
                "source": "newave",
                "gh_mw": 3.5,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 10.0,
                "q_m3s": 0.0,
                "source": "novomodelo",
                "gh_mw": 0.0,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 10.0,
                "q_m3s": 5.0,
                "source": "novomodelo",
                "gh_mw": 2.6,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 20.0,
                "q_m3s": 0.0,
                "source": "novomodelo",
                "gh_mw": 1.1,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "v_hm3": 20.0,
                "q_m3s": 5.0,
                "source": "novomodelo",
                "gh_mw": 3.6,
            },
        ]
    )
    spill = _spill_frame(
        [
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "s_m3s": 0.0,
                "source": "newave",
                "gh_mw": 3.5,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "s_m3s": 10.0,
                "source": "newave",
                "gh_mw": 3.0,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "s_m3s": 0.0,
                "source": "novomodelo",
                "gh_mw": 3.6,
            },
            {
                "novomodelo_id": 0,
                "plant_name": "RES",
                "stage": 0,
                "s_m3s": 10.0,
                "source": "novomodelo",
                "gh_mw": 3.0,
            },
        ]
    )
    html = fpha_detail_chart(surface, spill)
    assert "fpha-plant" in html and "fpha-stage" in html
    assert "fpha-surf" in html
    assert "'surface'" in html  # 3D surface traces, not heatmaps
    assert "updatemenus" in html and "Difference" in html  # toggle buttons
    assert "fpha-spill" in html
    assert '<option value="0">RES</option>' in html
    # n_v=2 is embedded so the JS renders 3D surfaces (not the run-of-river line).
    assert '"n_v":2' in html.replace(" ", "")


def test_fpha_detail_chart_empty_message() -> None:
    from novomodelo_bridge.comparators.charts import fpha_detail_chart

    out = fpha_detail_chart(_surface_frame([]), _spill_frame([]))
    assert "No production-function (FPHA) data" in out


def _split_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    from novomodelo_bridge.comparators.fpha import FPHA_SPLIT_SCHEMA

    return pl.DataFrame(
        [{c: r.get(c) for c in FPHA_SPLIT_SCHEMA} for r in rows],
        schema=FPHA_SPLIT_SCHEMA,
    )


def test_fpha_split_table_ranks_by_the_gap_in_mw() -> None:
    """SMALL has the larger relative gap, BIG the larger gap in MW."""
    from novomodelo_bridge.comparators.charts import fpha_split_table

    split = _split_frame(
        [
            {
                "novomodelo_id": 0,
                "plant_name": "SMALL",
                "stage": 0,
                "tie_share": 0.0,
                "q_source_m3s": 10.0,
                "rho_source": 1.0,
                "rho_novomodelo": 0.5,
                "d_total": -0.5,
                "d_model": -0.000001,
            },
            {
                "novomodelo_id": 1,
                "plant_name": "BIG",
                "stage": 0,
                "tie_share": 0.25,
                "q_source_m3s": 1000.0,
                "rho_source": 1.0,
                "rho_novomodelo": 0.9,
                "d_total": -0.1,
            },
        ]
    )

    html = fpha_split_table(split, "DECOMP")

    assert html.index("BIG") < html.index("SMALL")
    assert ">-100.0<" in html and ">-5.0<" in html
    assert ">25.0%<" in html
    # A part that rounds to zero prints unsigned-zero, not "-0.00%".
    assert "-0.00%" not in html and "+0.00%" in html
    assert "DECOMP fit vs exact" in html


def test_fpha_split_table_empty_message() -> None:
    from novomodelo_bridge.comparators.charts import fpha_split_table

    assert "No operating-point comparison" in fpha_split_table(_split_frame([]))


def test_tie_share_table_lists_each_stage() -> None:
    from novomodelo_bridge.comparators.charts import tie_share_table

    shares = pl.DataFrame(
        {
            "stage": [1, 0],
            "source_tie_share": [0.5, None],
            "novomodelo_tie_share": [0.125, 0.0],
        }
    )

    html = tie_share_table(shares, "DECOMP")

    assert html.index(">0<") < html.index(">1<")
    assert ">50.0%<" in html and ">12.5%<" in html and ">—<" in html
    assert tie_share_table(shares.clear()) == ""


def test_fpha_slice_chart_embeds_each_plant_with_fit_inputs() -> None:
    """Plant 1 has slice curves but no fit-input row, so it is left out."""
    from novomodelo_bridge.comparators.charts import fpha_slice_chart
    from novomodelo_bridge.comparators.operating_points import (
        FPHA_FIT_INPUTS_SCHEMA,
        FPHA_SLICE_SCHEMA,
    )

    slices = pl.DataFrame(
        [
            (cid, 0, curve, q, q * 0.5)
            for cid in (0, 1)
            for curve in ("source_planes", "novomodelo_planes", "exact")
            for q in (0.0, 50.0, 100.0)
        ],
        schema=FPHA_SLICE_SCHEMA,
        orient="row",
    )
    fit_inputs = pl.DataFrame(
        [
            {
                **{c: None for c in FPHA_FIT_INPUTS_SCHEMA},
                "novomodelo_id": 0,
                "plant_name": "ALPHA",
                "stage": 0,
                "source_q_m3s": 40.0,
                "source_gh_mw": 20.0,
            }
        ],
        schema=FPHA_FIT_INPUTS_SCHEMA,
    )

    html = fpha_slice_chart(slices, fit_inputs, _split_frame([]), "DECOMP")

    assert '<option value="0">ALPHA</option>' in html
    assert '<option value="1">' not in html
    assert '"source_q_m3s":40.0' in html
    assert "DECOMP planes" in html
    assert "No operating-point comparison" in fpha_slice_chart(
        slices.clear(), fit_inputs, _split_frame([])
    )


def test_fpha_slice_chart_draws_a_plant_only_one_side_has_as_one_series() -> None:
    from novomodelo_bridge.comparators.charts import fpha_slice_chart
    from novomodelo_bridge.comparators.operating_points import (
        FPHA_FIT_INPUTS_SCHEMA,
        FPHA_SLICE_SCHEMA,
    )

    curve_of = {
        1: ("source_planes", "source"),
        2: ("novomodelo_planes_own", "novomodelo"),
    }
    slices = pl.DataFrame(
        [
            (cid, 0, curve, q, q * 0.5)
            for cid, (curve, _) in curve_of.items()
            for q in (0.0, 50.0, 100.0)
        ],
        schema=FPHA_SLICE_SCHEMA,
        orient="row",
    )
    fit_inputs = pl.DataFrame(
        [
            {
                "novomodelo_id": cid,
                "plant_name": f"LONE{cid}",
                "stage": 0,
                f"{prefix}_q_m3s": 40.0,
                f"{prefix}_gh_mw": 20.0,
            }
            for cid, (_, prefix) in curve_of.items()
        ],
        schema=FPHA_FIT_INPUTS_SCHEMA,
    )

    html = fpha_slice_chart(slices, fit_inputs, _split_frame([]))

    match = re.search(r"var opData = (\{.*\});\n", html)
    assert match is not None
    data = json.loads(match.group(1))
    drawn = {cid: plant["byStage"]["0"] for cid, plant in data.items()}
    assert {cid: d["curves"] for cid, d in drawn.items()} == {
        "1": {"source_planes": [0.0, 25.0, 50.0]},
        "2": {"novomodelo_planes_own": [0.0, 25.0, 50.0]},
    }
    assert [d["q"] for d in drawn.values()] == [[0.0, 50.0, 100.0]] * 2
    assert drawn["1"]["fit"]["novomodelo_q_m3s"] is None
    assert drawn["2"]["fit"]["source_q_m3s"] is None


def test_one_sided_surfaces_sample_that_sides_planes_alone() -> None:
    from novomodelo_bridge.comparators.analyze import one_sided_fpha_surfaces

    plane = {
        "periodo": 0,
        "plane_id": 1,
        "fator_correcao": 1.0,
        "gamma_0": 1.0,
        "gamma_v": 0.0,
        "gamma_q": 0.5,
        "gamma_s": -0.01,
        "gamma_lat": 0.0,
    }
    node = {
        "periodo": 0,
        "v_min_hm3": 10.0,
        "v_max_hm3": 20.0,
        "n_v": 2,
        "q_min_m3s": 0.0,
        "q_max_m3s": 10.0,
        "n_q": 2,
        "gh_min_mw": 0.0,
        "gh_max_mw": 60.0,
        "tipo": 1,
    }
    planes = _nw_planes([{**plane, "newave_code": code} for code in (7, 8, 9)])
    grid = _nw_grid([{**node, "newave_code": code} for code in (7, 9)])

    surface, spill = one_sided_fpha_surfaces(
        planes, grid, {7: "NOVA", 8: "NO_GRID"}, "reference"
    )

    keys = ["novomodelo_id", "plant_name", "stage", "source"]
    assert surface.select(keys).unique().rows() == [(7, "NOVA", 0, "newave")]
    assert spill.select(keys).unique().rows() == [(7, "NOVA", 0, "newave")]
    assert surface["gh_mw"].to_list() == [1.0, 6.0, 1.0, 6.0]
    assert spill["s_m3s"].max() == 20.0


def test_novomodelo_surfaces_use_the_plants_own_range() -> None:
    from novomodelo_bridge.comparators.analyze import novomodelo_fpha_surfaces
    from novomodelo_bridge.comparators.fpha import PlantRange

    plane = {
        "stage_id": 1,
        "plane_id": 0,
        "gamma_0": 2.0,
        "gamma_v": 0.0,
        "gamma_q": 0.5,
        "gamma_s": 0.0,
        "kappa": 0.5,
        "valid_v_min_hm3": None,
        "valid_v_max_hm3": None,
        "valid_q_max_m3s": None,
    }
    planes = _cb_planes([{**plane, "hydro_id": code} for code in (300, 301, 302)])

    surface, spill = novomodelo_fpha_surfaces(
        planes,
        {300: PlantRange(100.0, 200.0, 10.0), 301: PlantRange(0.0, 0.0, 0.0)},
        {300: "LONE", 301: "IDLE", 302: "UNLISTED"},
        "compared",
    )

    keys = ["novomodelo_id", "plant_name", "stage", "source"]
    assert surface.select(keys).unique().rows() == [(300, "LONE", 1, "novomodelo")]
    assert spill.select(keys).unique().rows() == [(300, "LONE", 1, "novomodelo")]
    assert sorted(surface["v_hm3"].unique()) == [100.0, 125.0, 150.0, 175.0, 200.0]
    assert sorted(surface["q_m3s"].unique()) == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert surface.filter(pl.col("q_m3s") == 0.0)["gh_mw"].unique().to_list() == [1.0]


def _sided_surfaces() -> tuple[pl.DataFrame, pl.DataFrame]:
    """A pair (0), a reference-only plant (7) and a compared-only plant (300)."""
    sources = {0: ("newave", "novomodelo"), 7: ("newave",), 300: ("novomodelo",)}
    names = {0: "PAIR", 7: "NOVA", 300: "LONE"}
    keys = [
        {"novomodelo_id": i, "plant_name": names[i], "stage": 0, "source": source}
        for i, held in sources.items()
        for source in held
    ]
    surface = _surface_frame(
        [
            {**key, "v_hm3": v, "q_m3s": q, "gh_mw": q}
            for key in keys
            for v in (10.0, 20.0)
            for q in (0.0, 5.0)
        ]
    )
    spill = _spill_frame(
        [{**key, "s_m3s": s, "gh_mw": 1.0} for key in keys for s in (0.0, 10.0)]
    )
    return surface, spill


def _option_groups(html: str) -> dict[str, list[str]]:
    return {
        label: re.findall(r"<option [^>]*>(.*?)</option>", body)
        for label, body in re.findall(r'<optgroup label="(.*?)">(.*?)</optgroup>', html)
    }


def test_fpha_detail_chart_lists_a_plant_of_one_side_apart() -> None:
    from novomodelo_bridge.comparators.charts import fpha_detail_chart

    surface, spill = _sided_surfaces()

    html = fpha_detail_chart(surface, spill, "DECOMP")

    assert _option_groups(html) == {
        "Only in DECOMP": ["NOVA (7) - only in DECOMP"],
        "Only in Novomodelo": ["LONE (300) - only in Novomodelo"],
    }
    assert re.findall(r"<option [^>]*>(.*?)</option>", html)[0] == "PAIR"
    match = re.search(r"var fphaData = (\{.*\});\n", html)
    assert match is not None
    data = json.loads(match.group(1))
    assert {cid: plant.get("side") for cid, plant in data.items()} == {
        "0": None,
        "7": "reference",
        "300": "compared",
    }
    assert "if (p.side) {" in html

    paired = fpha_detail_chart(
        surface.filter(pl.col("novomodelo_id") == 0), spill, "DECOMP"
    )
    assert "<optgroup" not in paired
    assert "p.side" not in paired


def test_fpha_slice_chart_lists_a_plant_of_one_side_apart() -> None:
    from novomodelo_bridge.comparators.charts import fpha_slice_chart
    from novomodelo_bridge.comparators.operating_points import (
        FPHA_FIT_INPUTS_SCHEMA,
        FPHA_SLICE_SCHEMA,
    )

    slices = pl.DataFrame(
        [
            (cid, 0, "source_planes", q, q * 0.5)
            for cid in (0, 1, 2)
            for q in (0.0, 50.0)
        ],
        schema=FPHA_SLICE_SCHEMA,
        orient="row",
    )
    fit_inputs = pl.DataFrame(
        [{"novomodelo_id": i, "plant_name": f"P{i}", "stage": 0} for i in (0, 1, 2)],
        schema=FPHA_FIT_INPUTS_SCHEMA,
    )

    html = fpha_slice_chart(
        slices, fit_inputs, _sided_split(None, "reference", "compared"), "DECOMP"
    )

    assert _option_groups(html) == {
        "Only in DECOMP": ["P1 (1) - only in DECOMP"],
        "Only in Novomodelo": ["P2 (2) - only in Novomodelo"],
    }
    assert '<option value="0">P0</option>' in html


def _one_sided_metrics() -> pl.DataFrame:
    """Two paired plants and one the reference alone has, with 12 planes."""
    paired = _fpha_metrics([0.01, 0.12])
    lone = pl.DataFrame(
        {
            "novomodelo_id": [7],
            "plant_name": ["LONE"],
            "stage": [0],
            "n_planes_newave": [12],
            "n_planes_novomodelo": [None],
            "n_v": [1],
            "nmae": [None],
            "bias": [None],
            "max_abs_dev": [None],
            "gh_max_ratio": [None],
        },
        schema=paired.schema,
    )
    return pl.concat(
        [
            paired.with_columns(side=pl.lit(None, pl.Utf8)),
            lone.with_columns(side=pl.lit("reference")),
        ]
    )


def test_fpha_metrics_table_one_sided_plant_is_listed_last_and_not_counted() -> None:
    from novomodelo_bridge.comparators.analyze import fpha_metric_summary
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    metrics = _one_sided_metrics()
    summary = fpha_metric_summary(metrics)
    assert summary.filter(pl.col("plant_name") == "LONE")["side"].to_list() == [
        "reference"
    ]

    html = fpha_metrics_table(metrics)

    shown, full = html.split('<details class="fold">')
    assert (
        "1 of 2 plants fit NEWAVE's surface within 5% NMAE at every stage; the one "
        "beyond it is listed below. 1 plant on one side only is listed in the full "
        "table."
    ) in shown
    assert "LONE" not in shown and "A dash is" not in shown
    assert "<summary>All 3 plants</summary>" in full
    assert "A dash is a value the plant does not have" in full
    lone_row = full[full.index("LONE") :]
    assert "<td>12/—</td>" in lone_row
    assert lone_row.count('title="Not in Novomodelo"') == 4
    assert html.count("Not in Novomodelo") == 8  # title and aria-label of each


def test_fpha_metrics_table_one_sided_plants_alone_have_no_count() -> None:
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    html = fpha_metrics_table(_one_sided_metrics().tail(1))

    assert html.startswith("<table")
    assert "fold-summary" not in html
    assert "LONE" in html


def test_fpha_metrics_table_without_a_lone_plant_has_no_side() -> None:
    from novomodelo_bridge.comparators.analyze import fpha_metric_summary
    from novomodelo_bridge.comparators.charts import fpha_metrics_table

    metrics = _fpha_metrics([0.01, 0.12])

    assert fpha_metric_summary(metrics).columns == [
        "novomodelo_id",
        "plant_name",
        "n_v",
        "planes_nw",
        "planes_cb",
        "mean_nmae",
        "worst_nmae",
        "mean_bias",
        "ghr_min",
        "ghr_max",
    ]
    html = fpha_metrics_table(metrics)
    assert fpha_metrics_table(metrics.with_columns(side=pl.lit(None, pl.Utf8))) == html
    assert "Not in" not in html and "A dash is" not in html


@pytest.mark.parametrize(
    ("side", "filled", "empty"),
    [
        ("reference", "n_planes_newave", "n_planes_novomodelo"),
        ("compared", "n_planes_novomodelo", "n_planes_newave"),
    ],
)
def test_one_sided_fpha_metrics_fill_only_that_sides_plane_count(
    side: Side, filled: str, empty: str
) -> None:
    from novomodelo_bridge.comparators.analyze import (
        fpha_metric_summary,
        one_sided_fpha_metrics,
    )

    metrics = one_sided_fpha_metrics({(66, 1): 3, (66, 0): 12}, {66: "LONE"}, side)

    assert metrics.columns == [*FPHA_METRICS_SCHEMA, "side"]
    assert metrics.select("novomodelo_id", "plant_name", "stage", filled).rows() == [
        (66, "LONE", 0, 12),
        (66, "LONE", 1, 3),
    ]
    for column in (empty, "n_v", "nmae", "bias", "max_abs_dev", "gh_max_ratio"):
        assert metrics[column].null_count() == 2
    assert metrics["side"].to_list() == [side, side]
    assert fpha_metric_summary(metrics)["side"].to_list() == [side]


def test_one_sided_fpha_metrics_without_a_fitted_plane_have_no_row() -> None:
    from novomodelo_bridge.comparators.analyze import one_sided_fpha_metrics

    metrics = one_sided_fpha_metrics({}, {66: "LONE"}, "reference")

    assert metrics.is_empty()
    assert metrics.columns == [*FPHA_METRICS_SCHEMA, "side"]


def _sided_split(*sides: str | None) -> pl.DataFrame:
    """One split row per side given; a lone row holds its own side's values."""
    own = {
        "reference": {"gh_source_mw": 120.0, "rho_source": 0.75},
        "compared": {"rho_novomodelo": 0.65},
    }
    fit = {"reference": "fit_error_source", "compared": "fit_error_novomodelo"}
    paired = {
        "tie_share": 0.0,
        "q_source_m3s": 10.0,
        "gh_source_mw": 9.0,
        "rho_source": 0.9,
        "rho_novomodelo": 0.8,
        "d_total": -0.1,
    }
    return _split_frame(
        [
            {"novomodelo_id": i, "plant_name": f"P{i}", "stage": 0}
            | (paired if side is None else {**own[side], fit[side]: 0.02})
            for i, side in enumerate(sides)
        ]
    ).with_columns(side=pl.Series("side", list(sides), dtype=pl.Utf8))


@pytest.mark.parametrize(
    ("side", "absent", "missing", "shown"),
    [
        ("reference", "Novomodelo", 7, [">120.0<", ">0.750<", ">+2.00%<"]),
        ("compared", "NEWAVE", 8, [">0.650<", ">+2.00%<"]),
    ],
)
def test_fpha_split_table_one_sided_row_shows_its_values_alone(
    side: str, absent: str, missing: int, shown: list[str]
) -> None:
    from novomodelo_bridge.comparators.charts import fpha_split_table

    html = fpha_split_table(_sided_split(None, side))

    rows = html.split("<tbody>")[1].split("</tr>")
    assert "P0" in rows[0] and "Not in" not in rows[0]
    assert rows[1].count(f'title="Not in {absent}"') == missing
    assert all(value in rows[1] for value in shown)
    assert "A dash is a value the plant does not have" in html


def test_fpha_split_table_one_sided_note_needs_a_lone_row() -> None:
    from novomodelo_bridge.comparators.charts import fpha_split_table

    split = _sided_split(None)

    html = fpha_split_table(split)

    assert html == fpha_split_table(split.drop("side"))
    assert "Not in" not in html and "A dash is" not in html


@pytest.mark.parametrize("table", ["fpha_metrics_table", "fpha_split_table"])
def test_fpha_tables_refuse_an_unknown_side(table: str) -> None:
    from novomodelo_bridge.comparators import charts

    frames = {
        "fpha_metrics_table": _fpha_metrics([0.01]),
        "fpha_split_table": _sided_split(None),
    }

    with pytest.raises(ValueError, match="unknown side 'both'"):
        getattr(charts, table)(frames[table].with_columns(side=pl.lit("both")))
