"""Pytest fixtures for dessem/exporters/fcf tests.

Provides synthetic Novomodelo case inputs and policy checkpoint fixtures.
All fixtures are generated programmatically - no external data dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.decomp.case_identity import SourceHydro
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import (
    BlockInfo,
    BusInfo,
    CaseInputs,
    CommitmentWindow,
    HydroInfo,
    StageInfo,
    ThermalInfo,
)
from novomodelo_bridge.dessem.exporters.fcf.core.layout import CutBlockOffsets
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import (
    SourceGnlThermal,
)
from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
    AffinePieceRecord,
    EntitySlotRecord,
    ManifestEdgeRecord,
    ManifestNodeRecord,
    PolicyManifest,
    StageCutPool,
)
from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck
from tests.novomodelo_output_builders import write_infofcf_simulation


def weekly_windows(
    thermal_id: int, values_mw: Sequence[float] = (0.0, 0.0, 0.0)
) -> tuple[CommitmentWindow, ...]:
    """One commitment window per value, on the builders' contiguous weeks from 2026-01-01."""
    return tuple(
        CommitmentWindow(
            thermal_id=thermal_id,
            start_date=date(2026, 1, 1) + timedelta(days=7 * k),
            end_date=date(2026, 1, 8) + timedelta(days=7 * k),
            value_mw=value_mw,
        )
        for k, value_mw in enumerate(values_mw)
    )


def write_commitments(case_dir: Path, windows: Sequence[CommitmentWindow]) -> None:
    (case_dir / "initial_conditions.json").write_text(
        json.dumps(
            {
                "past_anticipated_commitments": [
                    {
                        "thermal_id": w.thermal_id,
                        "start_date": w.start_date.isoformat(),
                        "end_date": w.end_date.isoformat(),
                        "value_mw": w.value_mw,
                    }
                    for w in windows
                ]
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def synthetic_manifest() -> PolicyManifest:
    """A minimal synthetic policy manifest with 3 stages, 4 nodes, 3 pools."""
    nodes = tuple(
        ManifestNodeRecord(id=i, stage_id=min(i, 2), pool_id=min(i, 2))
        for i in range(4)
    )
    edges = (
        ManifestEdgeRecord(source_id=0, target_id=1, probability=0.5),
        ManifestEdgeRecord(source_id=0, target_id=2, probability=0.5),
        ManifestEdgeRecord(source_id=1, target_id=3, probability=1.0),
    )
    return PolicyManifest(
        format_version=4,
        novomodelo_version="0.1.0",
        created_at="2026-01-01T00:00:00Z",
        num_stages=3,
        n_pools=3,
        completed_iterations=10,
        nodes=nodes,
        edges=edges,
    )


@pytest.fixture
def synthetic_slots() -> tuple[EntitySlotRecord, ...]:
    """Synthetic entity slots: 3 hydro storage + 2 anticipated thermal."""
    sentinel = -2147483648
    return (
        EntitySlotRecord(
            entity_type=0,
            entity_id=101,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=sentinel,
            interval_end=sentinel,
        ),
        EntitySlotRecord(
            entity_type=0,
            entity_id=102,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=sentinel,
            interval_end=sentinel,
        ),
        EntitySlotRecord(
            entity_type=0,
            entity_id=103,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=sentinel,
            interval_end=sentinel,
        ),
        EntitySlotRecord(
            entity_type=2,
            entity_id=100,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=20260201,
            interval_end=20260301,
        ),
        EntitySlotRecord(
            entity_type=2,
            entity_id=100,
            subindex=1,
            was_active=True,
            reference_date=sentinel,
            interval_start=20260301,
            interval_end=20260401,
        ),
    )


@pytest.fixture
def synthetic_pieces(
    synthetic_slots: tuple[EntitySlotRecord, ...],
) -> tuple[AffinePieceRecord, ...]:
    """Synthetic affine pieces (cuts) for testing."""
    n_slots = len(synthetic_slots)
    pieces = []
    for i in range(5):
        coefficients = np.array(
            [100.0 * (i + 1) + j for j in range(n_slots)], dtype=np.float64
        )
        coefficients.setflags(write=False)
        pieces.append(
            AffinePieceRecord(
                slot_index=i,
                iteration=i // 2,
                forward_pass_index=i % 2,
                intercept=1000.0 * (i + 1),
                coefficients=coefficients,
                is_active=True,
            )
        )
    return tuple(pieces)


@pytest.fixture
def synthetic_pool(
    synthetic_slots: tuple[EntitySlotRecord, ...],
    synthetic_pieces: tuple[AffinePieceRecord, ...],
) -> StageCutPool:
    """A synthetic stage cut pool."""
    return StageCutPool(
        stage_id=0,
        node_id=0,
        graph_stage_id=0,
        state_dimension=len(synthetic_slots),
        capacity=100,
        warm_start_count=0,
        populated_count=len(synthetic_pieces),
        cost_scale_factor=1.0,
        slots=synthetic_slots,
        pieces=synthetic_pieces,
    )


@pytest.fixture
def synthetic_inputs() -> CaseInputs:
    """Synthetic Novomodelo case inputs."""
    stages = tuple(
        StageInfo(
            id=i,
            start_date=f"2026-01-{1 + 7 * i:02d}",
            end_date=f"2026-01-{8 + 7 * i:02d}",
            blocks=(
                BlockInfo(id=0, name="leve", hours=24.0),
                BlockInfo(id=1, name="media", hours=72.0),
                BlockInfo(id=2, name="pesada", hours=72.0),
            ),
            storage_state=True,
            inflow_lags_state=False,
        )
        for i in range(3)
    )
    hydros = (
        HydroInfo(
            id=101,
            name="UHE_A",
            downstream_id=None,
            min_storage_hm3=0.0,
            max_storage_hm3=100.0,
        ),
        HydroInfo(
            id=102,
            name="UHE_B",
            downstream_id=101,
            min_storage_hm3=0.0,
            max_storage_hm3=200.0,
        ),
        HydroInfo(
            id=103,
            name="UHE_C",
            downstream_id=101,
            min_storage_hm3=0.0,
            max_storage_hm3=150.0,
        ),
    )
    thermals = (
        ThermalInfo(
            id=100,
            name="GNL_A",
            bus_id=1,
            lead_time_hours=1512.0,
            cost_per_mwh=200.0,
        ),
        ThermalInfo(
            id=101,
            name="CONV_A",
            bus_id=2,
            lead_time_hours=None,
            cost_per_mwh=150.0,
        ),
    )
    buses = (
        BusInfo(id=1, name="SE"),
        BusInfo(id=2, name="S"),
        BusInfo(id=3, name="NE"),
        BusInfo(id=4, name="N"),
        BusInfo(id=11, name="FC"),
        BusInfo(id=6, name="IV"),
    )
    return CaseInputs(
        stages=stages,
        hydros=hydros,
        thermals=thermals,
        buses=buses,
        annual_discount_rate=0.12,
        past_anticipated_commitments=weekly_windows(100),
    )


@pytest.fixture
def synthetic_offsets() -> CutBlockOffsets:
    """Offsets for 3 hydros, 2 GNL submarkets, 3 stages, 3 blocks."""
    return CutBlockOffsets(
        rhs=0,
        pi_varm=1,
        pi_qdefp=4,
        pi_gnl=4,  # 1 + 3 hydros
        ncoef=4 + 2 * 3 * 3,  # pi_varm + n_sbm_gnl * n_estagios * n_patamares
        n_sbm_gnl=2,
        n_estagios=3,
        n_patamares=3,
    )


@pytest.fixture
def synthetic_source(tmp_path: Path) -> SourceDeck:
    """The deck `synthetic_case_dir` was converted from; a hydro id is its plant
    code and a bus id its subsystem code."""
    return SourceDeck(
        directory=tmp_path / "deck",
        revision="rv0",
        hydros={
            101: SourceHydro(code=101, name="UHE_A"),
            102: SourceHydro(code=102, name="UHE_B"),
            103: SourceHydro(code=103, name="UHE_C"),
        },
        gnl_thermals=(SourceGnlThermal(code=86, name="GNL_A", lag_months=3),),
        names=EntityNames(
            hydros={101: "UHE_A", 102: "UHE_B", 103: "UHE_C"},
            buses={1: "SE", 2: "S", 3: "NE", 4: "N", 6: "IV", 11: "FC"},
        ),
    )


@pytest.fixture
def synthetic_case_dir(tmp_path: Path, synthetic_inputs: CaseInputs) -> Path:
    """Create a minimal synthetic Novomodelo case directory with JSON files."""
    case_dir = tmp_path / "synthetic_case"
    case_dir.mkdir()
    system_dir = case_dir / "system"
    system_dir.mkdir()

    # stages.json
    stages_data = {
        "policy_graph": {"annual_discount_rate": synthetic_inputs.annual_discount_rate},
        "stages": [
            {
                "id": s.id,
                "start_date": s.start_date,
                "end_date": s.end_date,
                "blocks": [
                    {"id": b.id, "name": b.name, "hours": b.hours} for b in s.blocks
                ],
                "state_variables": {
                    "storage": s.storage_state,
                    "inflow_lags": s.inflow_lags_state,
                },
            }
            for s in synthetic_inputs.stages
        ],
    }
    (case_dir / "stages.json").write_text(
        json.dumps(stages_data, indent=2), encoding="utf-8"
    )

    # hydros.json
    hydros_data = {
        "hydros": [
            {
                "id": h.id,
                "name": h.name,
                "downstream_id": h.downstream_id,
                "reservoir": {
                    "min_storage_hm3": h.min_storage_hm3,
                    "max_storage_hm3": h.max_storage_hm3,
                },
            }
            for h in synthetic_inputs.hydros
        ]
    }
    (system_dir / "hydros.json").write_text(
        json.dumps(hydros_data, indent=2), encoding="utf-8"
    )

    # thermals.json
    thermals_data = {
        "thermals": [
            {
                "id": t.id,
                "name": t.name,
                "bus_id": t.bus_id,
                "cost_per_mwh": t.cost_per_mwh,
                **(
                    {"anticipated_config": {"lead_time_hours": t.lead_time_hours}}
                    if t.lead_time_hours is not None
                    else {}
                ),
            }
            for t in synthetic_inputs.thermals
        ]
    }
    (system_dir / "thermals.json").write_text(
        json.dumps(thermals_data, indent=2), encoding="utf-8"
    )

    write_commitments(case_dir, synthetic_inputs.past_anticipated_commitments)

    # buses.json
    buses_data = {
        "buses": [{"id": b.id, "name": b.name} for b in synthetic_inputs.buses]
    }
    (system_dir / "buses.json").write_text(
        json.dumps(buses_data, indent=2), encoding="utf-8"
    )

    return case_dir


#: The load-block hours of February 2026, the month after `synthetic_case_dir`'s
#: study, in `medium_term_dir`.
MEDIUM_TERM_FEBRUARY_HOURS = (98.0, 252.0, 322.0)


def write_medium_term_case(medium_term_dir: Path) -> Path:
    """Write a medium-term case holding only stages.json, monthly from January 2026."""
    medium_term_dir.mkdir(exist_ok=True)
    months = (
        ("2026-01-01", "2026-02-01", (100.0, 280.0, 364.0)),
        ("2026-02-01", "2026-03-01", MEDIUM_TERM_FEBRUARY_HOURS),
        ("2026-03-01", "2026-04-01", (100.0, 280.0, 364.0)),
    )
    stages_data = {
        "policy_graph": {"annual_discount_rate": 0.12},
        "stages": [
            {
                "id": stage_id,
                "start_date": start,
                "end_date": end,
                "blocks": [
                    {"id": block_id, "name": name, "hours": block_hours}
                    for block_id, (name, block_hours) in enumerate(
                        zip(("leve", "media", "pesada"), hours, strict=True)
                    )
                ],
                "state_variables": {"storage": True, "inflow_lags": True},
            }
            for stage_id, (start, end, hours) in enumerate(months)
        ],
    }
    (medium_term_dir / "stages.json").write_text(
        json.dumps(stages_data, indent=2), encoding="utf-8"
    )
    return medium_term_dir


@pytest.fixture
def medium_term_dir(tmp_path: Path) -> Path:
    """A medium-term case whose stages.json covers the month after the synthetic study."""
    return write_medium_term_case(tmp_path / "medium_term_case")


@pytest.fixture
def gnl_case_dir(synthetic_case_dir: Path) -> Path:
    """`synthetic_case_dir` with a second GNL thermal, GNL_B, and stage 1's blocks at 27, 68 and 73 h."""
    stages_path = synthetic_case_dir / "stages.json"
    stages = json.loads(stages_path.read_text(encoding="utf-8"))
    for block, hours in zip(
        stages["stages"][1]["blocks"], (27.0, 68.0, 73.0), strict=True
    ):
        block["hours"] = hours
    stages_path.write_text(json.dumps(stages), encoding="utf-8")

    thermals_path = synthetic_case_dir / "system" / "thermals.json"
    thermals = json.loads(thermals_path.read_text(encoding="utf-8"))
    thermals["thermals"].append(
        {
            "id": 102,
            "name": "GNL_B",
            "bus_id": 3,
            "cost_per_mwh": 300.0,
            "anticipated_config": {"lead_time_hours": 1512.0},
        }
    )
    thermals_path.write_text(json.dumps(thermals), encoding="utf-8")
    write_commitments(synthetic_case_dir, weekly_windows(100) + weekly_windows(102))
    return synthetic_case_dir


@pytest.fixture
def gnl_source(synthetic_source: SourceDeck) -> SourceDeck:
    """`synthetic_source` declaring GNL plants 86 GNL_A and 87 GNL_B, both lag 2."""
    return replace(
        synthetic_source,
        gnl_thermals=(
            SourceGnlThermal(code=86, name="GNL_A", lag_months=2),
            SourceGnlThermal(code=87, name="GNL_B", lag_months=2),
        ),
    )


@pytest.fixture
def sb_source(synthetic_source: SourceDeck) -> SourceDeck:
    """`synthetic_source` with the deck's SB records SE, S, NE, N and FC at codes 1, 2, 3, 4 and 11."""
    return replace(
        synthetic_source,
        bus_codes=(1, 2, 3, 4, 11),
        bus_names=("SE", "S", "NE", "N", "FC"),
    )


@pytest.fixture
def simulated_case_dir(synthetic_case_dir: Path, synthetic_inputs: CaseInputs) -> Path:
    """`synthetic_case_dir` with a simulation of two equiprobable scenarios.

    Every bus holds a spot price and GNL thermal 100 a generation that depend on
    the load block only.
    """
    stages_path = synthetic_case_dir / "stages.json"
    stages_json = stages_path.read_text(encoding="utf-8")
    write_infofcf_simulation(
        synthetic_case_dir,
        scenarios=(0, 1),
        stage_blocks={
            s.id: [(b.id, b.hours) for b in s.blocks] for s in synthetic_inputs.stages
        },
        bus_ids=[bus.id for bus in synthetic_inputs.buses],
        gnl_thermal_ids=[100],
        spot_price=lambda _scenario, _stage, block, _bus: 100.0 + 10.0 * block,
        generation=lambda _scenario, _stage, block, _thermal: 50.0 + 5.0 * block,
        probabilities=(0.5, 0.5),
    )
    # The builder writes its own minimal stages.json over the case's.
    stages_path.write_text(stages_json, encoding="utf-8")
    return synthetic_case_dir


@pytest.fixture
def travel_time_case_dir(synthetic_case_dir: Path) -> Path:
    """`synthetic_case_dir` with UHE_B 240 h above UHE_A."""
    hydros_path = synthetic_case_dir / "system" / "hydros.json"
    hydros = json.loads(hydros_path.read_text(encoding="utf-8"))
    hydros["hydros"][1]["travel_time_hours"] = 240.0
    hydros_path.write_text(json.dumps(hydros), encoding="utf-8")
    return synthetic_case_dir
