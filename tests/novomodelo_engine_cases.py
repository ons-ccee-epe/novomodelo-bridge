"""The declared three-plant case that the novomodelo engine solves for tier-2 tests.

:func:`write_engine_case` writes a small hand-declared case: one bus, one
thermal, three plants with a declared inflow correlation, a periodic
autoregressive model of order 0 or 1, 36 monthly stages, an inflow history and
2000 out-of-sample simulation scenarios after one training iteration.
:func:`solve_engine_case` validates it, has novomodelo solve it and loads it as
the dashboard does. The module imports ``novomodelo`` only inside function
bodies, so it imports in an environment without ``novomodelo-python``.

The warm-up is never fixed here: the tests read it from the
``burn_in_occurrences`` column of the indicator table, and the solver asserts
that at least one cycle is left to compare.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.dashboard.data import DashboardData
from tests.inflow_quality_standard_errors import SEED

PLANTS = (1, 2, 3)
CYCLE_LENGTH = 12
STAGES = 36
SCENARIOS = 2000
MEAN_M3S = 100.0
STD_M3S = 30.0
CORRELATION = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
SEEDED_Z0 = (2.0, 0.0, -1.0)
HISTORY_YEARS = (1974, 2023)

_STUDY_YEAR = 2024
_HISTORY_MONTHS = (HISTORY_YEARS[1] - HISTORY_YEARS[0] + 1) * CYCLE_LENGTH
_STAGE_IDS = range(-CYCLE_LENGTH, STAGES)
_IN_OPERATION = {"operational_start_date": "2020-01-01"}


def psi(order: Literal[0, 1]) -> np.ndarray:
    """The persistence of each season and plant, shape ``(12, 3)``: zero at order 0."""
    if order == 0:
        return np.zeros((CYCLE_LENGTH, len(PLANTS)))
    return 0.8 - 0.1 * (np.arange(len(PLANTS)) + 1) * (
        np.arange(CYCLE_LENGTH)[:, None] % 3
    )


@dataclass(frozen=True)
class EngineCaseSpec:
    distribution: Literal["normal", "lognormal_3p"] = "normal"
    order: Literal[0, 1] = 1


@dataclass(frozen=True)
class SolvedEngineCase:
    case_dir: Path
    history: np.ndarray
    data: DashboardData
    diagnostics: tuple[dx.Diagnostic, ...]


def write_engine_case(case_dir: Path, spec: EngineCaseSpec) -> np.ndarray:
    """Write the case of *spec* under *case_dir* and return its inflow history.

    The history has shape ``(600, 3)`` in m³/s: row ``t`` is month ``t`` from
    January 1974, column ``j`` is plant ``PLANTS[j]``.
    """
    history = _history(spec.order)
    _write_system(case_dir)
    _write_stages(case_dir)
    _write_scenarios(case_dir, spec, history)
    _write_config(case_dir, spec)
    _write_json(
        case_dir / "boundary_conditions.json",
        {
            "hydros": [
                {
                    "hydro_id": plant,
                    "storage_hm3": 1000.0,
                    "recent_inflows": [
                        {
                            "start_date": _month_start(_STUDY_YEAR, -1).isoformat(),
                            "end_date": _month_start(_STUDY_YEAR, 0).isoformat(),
                            "value_m3s": MEAN_M3S + STD_M3S * z0,
                        }
                    ],
                }
                for plant, z0 in zip(PLANTS, SEEDED_Z0, strict=True)
            ],
            "thermals": [],
        },
    )
    return history


def solve_engine_case(case_dir: Path, spec: EngineCaseSpec) -> SolvedEngineCase:
    """Write, validate and solve the case of *spec* and load it as the dashboard does.

    Raises:
        AssertionError: novomodelo reports validation errors, or the warm-up
            leaves no full cycle of the horizon to compare.
    """
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope
    import novomodelo.run

    history = write_engine_case(case_dir, spec)
    errors = novomodelo.io.validate(str(case_dir))["errors"]
    assert not errors, f"novomodelo rejects the declared case: {errors}"
    novomodelo.run.run(str(case_dir), output_dir=str(case_dir / "output"))
    with dx.collect() as found:
        data = DashboardData.load(case_dir)
    quality = data.inflow_quality
    warm_up = {key: value for key, value in quality.header.items() if "burn_in" in key}
    burn_in = (
        quality.table.filter(
            (pl.col("side") == "synthetic") & (pl.col("entity_type") == "hydro")
        )
        .get_column("burn_in_occurrences")
        .max()
    )
    assert isinstance(burn_in, int), warm_up
    assert burn_in + CYCLE_LENGTH <= STAGES, (
        f"the warm-up leaves no full cycle of {STAGES} stages to compare: {warm_up}"
    )
    return SolvedEngineCase(case_dir, history, data, tuple(found))


def _month_start(year: int, months_after_january: int) -> date:
    return date(
        year + months_after_january // CYCLE_LENGTH,
        months_after_january % CYCLE_LENGTH + 1,
        1,
    )


def _history(order: Literal[0, 1]) -> np.ndarray:
    persistence = psi(order)
    factor = np.linalg.cholesky(CORRELATION)
    noise = np.random.default_rng(SEED).standard_normal((_HISTORY_MONTHS, len(PLANTS)))
    z = np.zeros(len(PLANTS))
    history = np.empty_like(noise)
    for month, eta in enumerate(noise):
        rho = persistence[month % CYCLE_LENGTH]
        z = rho * z + np.sqrt(1.0 - rho**2) * (factor @ eta)
        history[month] = MEAN_M3S + STD_M3S * z
    return history


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def _write_parquet(
    path: Path, rows: list[tuple[Any, ...]], schema: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)


def _write_system(case_dir: Path) -> None:
    system = case_dir / "system"
    _write_json(
        case_dir / "penalties.json",
        {
            "bus": {
                "deficit_segments": [{"depth_mw": None, "cost": 1000.0}],
                "excess_cost": 0.01,
            },
            "line": {"exchange_cost": 0.01},
            "hydro": {
                "spillage_cost": 0.01,
                "turbined_cost": 0.01,
                "diversion_cost": 0.01,
                "storage_violation_below_cost": 10000.0,
                "filling_target_violation_cost": 10000.0,
                "turbined_violation_below_cost": 10000.0,
                "outflow_violation_below_cost": 10000.0,
                "outflow_violation_above_cost": 10000.0,
                "generation_violation_below_cost": 10000.0,
                "fpha_violation_cost": 110000.0,
                "evaporation_violation_cost": 10000.0,
                "water_withdrawal_violation_cost": 10000.0,
            },
            "non_controllable_source": {"curtailment_cost": 0.005},
        },
    )
    _write_json(
        system / "buses.json",
        {
            "buses": [
                {
                    "id": 0,
                    "name": "B0",
                    **_IN_OPERATION,
                    "deficit_segments": [{"depth_mw": None, "cost": 1000.0}],
                }
            ]
        },
    )
    _write_json(system / "lines.json", {"lines": []})
    _write_json(
        system / "thermals.json",
        {
            "thermals": [
                {
                    "id": 0,
                    "name": "T0",
                    **_IN_OPERATION,
                    "bus_id": 0,
                    "generation": {"min_mw": 0.0, "max_mw": 200.0},
                    "cost_per_mwh": 50.0,
                }
            ]
        },
    )
    _write_json(system / "hydros.json", {"hydros": [_hydro(p) for p in PLANTS]})
    _write_json(
        system / "hydro_production_models.json",
        {
            "production_models": [
                {
                    "hydro_id": plant,
                    "selection_mode": "stage_ranges",
                    "stage_ranges": [
                        {
                            "start_stage_id": 0,
                            "end_stage_id": None,
                            "model": "constant_productivity",
                            "productivity_mw_per_m3s": 1.0,
                        }
                    ],
                }
                for plant in PLANTS
            ]
        },
    )


def _hydro(plant: int) -> dict[str, Any]:
    limits = {
        "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 1000.0,
        "min_generation_mw": 0.0,
        "max_generation_mw": 100.0,
    }
    return {
        "id": plant,
        "name": f"H{plant}",
        **_IN_OPERATION,
        "downstream_id": None,
        "reservoir": {"min_storage_hm3": 0.0, "max_storage_hm3": 2000.0},
        "outflow": {"min_outflow_m3s": 0.0, "max_outflow_m3s": 1000.0},
        "generation": {"model": "constant_productivity", **limits},
        "unit_groups": [{"id": 0, "name": f"H{plant}", "bus_id": 0, **limits}],
    }


def _write_stages(case_dir: Path) -> None:
    def window(stage_id: int) -> dict[str, Any]:
        return {
            "id": stage_id,
            "start_date": _month_start(_STUDY_YEAR, stage_id).isoformat(),
            "end_date": _month_start(_STUDY_YEAR, stage_id + 1).isoformat(),
            "season_id": stage_id % CYCLE_LENGTH,
        }

    _write_json(
        case_dir / "stages.json",
        {
            "policy_graph": {"type": "finite_horizon", "annual_discount_rate": 0.0},
            "season_definitions": {
                "cycle_type": "monthly",
                "seasons": [
                    {"id": s, "month_start": s + 1, "label": f"Month{s + 1}"}
                    for s in range(CYCLE_LENGTH)
                ],
            },
            "pre_study_stages": [window(s) for s in range(-CYCLE_LENGTH, 0)],
            "stages": [
                {
                    **window(stage_id),
                    "blocks": [{"id": 0, "name": "SINGLE", "hours": 730}],
                    "state_variables": {"storage": True, "inflow_lags": True},
                    "num_openings": 1,
                }
                for stage_id in range(STAGES)
            ],
        },
    )


def _write_scenarios(case_dir: Path, spec: EngineCaseSpec, history: np.ndarray) -> None:
    scenarios = case_dir / "scenarios"
    _write_parquet(
        scenarios / "inflow_seasonal_stats.parquet",
        [(p, s, MEAN_M3S, STD_M3S) for p in PLANTS for s in _STAGE_IDS],
        {
            "hydro_id": pl.Int32,
            "stage_id": pl.Int32,
            "mean_m3s": pl.Float64,
            "std_m3s": pl.Float64,
        },
    )
    # The coefficients cover the pre-study stages too: the engine takes a season's
    # model from a pre-study stage when it has one, and an uncovered one is an
    # order-0 model, so the synthetic deviation comes out wrong without a warning.
    # At order 0 the file is empty but present: without it the engine estimates
    # an autoregressive model from the history.
    persistence = psi(spec.order)
    _write_parquet(
        scenarios / "inflow_ar_coefficients.parquet",
        [
            (plant, stage_id, 1, persistence[stage_id % CYCLE_LENGTH, j])
            for j, plant in enumerate(PLANTS)
            for stage_id in _STAGE_IDS
            if spec.order == 1
        ],
        {
            "hydro_id": pl.Int32,
            "stage_id": pl.Int32,
            "lag": pl.Int32,
            "coefficient": pl.Float64,
        },
    )
    _write_parquet(
        scenarios / "load_seasonal_stats.parquet",
        [(0, s, 100.0, 0.0) for s in range(STAGES)],
        {
            "bus_id": pl.Int32,
            "stage_id": pl.Int32,
            "mean_mw": pl.Float64,
            "std_mw": pl.Float64,
        },
    )
    _write_json(
        scenarios / "correlation.json",
        {
            "method": "spectral",
            "profiles": {
                "default": {
                    "correlation_groups": [
                        {
                            "name": "all",
                            "entities": [{"type": "inflow", "id": p} for p in PLANTS],
                            "matrix": CORRELATION.tolist(),
                        }
                    ]
                }
            },
        },
    )
    _write_parquet(
        scenarios / "inflow_history.parquet",
        [
            (
                plant,
                _month_start(HISTORY_YEARS[0], month),
                _month_start(HISTORY_YEARS[0], month + 1),
                float(history[month, j]),
            )
            for month in range(_HISTORY_MONTHS)
            for j, plant in enumerate(PLANTS)
        ],
        {
            "hydro_id": pl.Int32,
            "start_date": pl.Date,
            "end_date": pl.Date,
            "value_m3s": pl.Float64,
        },
    )


def _write_config(case_dir: Path, spec: EngineCaseSpec) -> None:
    _write_json(
        case_dir / "config.json",
        {
            "training": {
                "selection": {"method": "sampled", "forward_passes": 1},
                "stopping_rules": [{"type": "iteration_limit", "limit": 1}],
            },
            "simulation": {
                "enabled": True,
                "selection": {"method": "sampled", "num_scenarios": SCENARIOS},
                "scenario_source": {
                    "seed": SEED,
                    "inflow": {"scheme": "out_of_sample"},
                },
            },
            "modeling": {
                "inflow_non_negativity": {"method": "truncation"},
                "inflow_residual": {"distribution": spec.distribution},
            },
            "exports": {"stochastic": True},
        },
    )
