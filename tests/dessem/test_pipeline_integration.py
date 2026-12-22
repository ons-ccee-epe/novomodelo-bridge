"""Integration tests for dessem/exporters/fcf/pipeline.py."""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import (
    CaseIdentityError,
    StaleRunOutputError,
    diagnostic_from_exception,
)
from novomodelo_bridge.decomp.case_identity import SourceHydro
from novomodelo_bridge.dessem.exporters.fcf.core.cortdeco_writer import (
    node_and_iteration,
)
from novomodelo_bridge.dessem.exporters.fcf.core.cross_check import (
    CortdecoContents,
    CortdecoCut,
    cross_check_pair,
    read_mapcut,
    reject_pair,
)
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import (
    InfofcfContent,
    Sisgnl,
    read_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import CaseInputs
from novomodelo_bridge.dessem.exporters.fcf.core.layout import (
    COST_FIELDS,
    RECORD_SIZE,
    TAMANHO_CORTE,
    LayoutError,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapcut_writer import (
    MapcutHeader,
    write_mapcut,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import (
    ENTITY_TYPE_ANTICIPATED_THERMAL,
    InflowLagAudit,
)
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import (
    Ptoper,
    read_ptoper,
)
from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
    UNDATED,
    AffinePieceRecord,
    EntitySlotRecord,
    ManifestEdgeRecord,
    ManifestNodeRecord,
    PolicyCheckpoint,
    PolicyManifest,
    StageCutPool,
)
from novomodelo_bridge.dessem.exporters.fcf.eco.audit_raw_cuts import eco_csv_path
from novomodelo_bridge.dessem.exporters.fcf.pipeline import (
    _ZERO_COST_PARCELS,
    EXPORT_PHASE_LABELS,
    ExportPhase,
    ExportSettings,
    _emit_cut_pool_mismatch,
    _emit_inflow_lag_drop_warning,
    protected_output_paths,
    run_export,
)
from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck
from tests.dessem.conftest import (
    FEBRUARY_BLOCK_HOURS,
    PATAMAR_FRACTIONS,
    weekly_windows,
    write_commitments,
)
from tests.novomodelo_output_builders import (
    write_corrupt_sim_parquet,
    write_infofcf_simulation,
    write_sim_entity_partition,
    write_storage_bounds,
)


def _make_pool(
    pool_id: int,
    node_id: int,
    graph_stage_id: int,
    slots: tuple[EntitySlotRecord, ...],
    n_pieces: int,
    warm_start: int = 0,
    zero_columns: tuple[int, ...] = (),
) -> StageCutPool:
    """Create a synthetic cut pool."""
    pieces = []
    n_slots = len(slots)
    for i in range(n_pieces):
        coef = np.array([100.0 + i + j for j in range(n_slots)], dtype=np.float64)
        coef[list(zero_columns)] = 0.0
        coef.setflags(write=False)
        pieces.append(
            AffinePieceRecord(
                slot_index=i,
                iteration=i + 1,
                forward_pass_index=i,
                intercept=1000.0 * (i + 1),
                coefficients=coef,
                is_active=True,
            )
        )
    return StageCutPool(
        stage_id=pool_id,
        node_id=node_id,
        graph_stage_id=graph_stage_id,
        state_dimension=n_slots,
        capacity=100,
        warm_start_count=warm_start,
        populated_count=n_pieces,
        cost_scale_factor=1.0,
        slots=slots,
        pieces=tuple(pieces),
    )


def _make_manifest(n_stages: int = 3, n_pools: int = 4) -> PolicyManifest:
    """Create a synthetic manifest with simple tree structure.

    Creates n_pools pools with n_stages stages. The last pool is the terminal.
    """
    nodes = [
        ManifestNodeRecord(id=i, stage_id=min(i, n_stages - 1), pool_id=i)
        for i in range(n_pools)
    ]
    edges = [
        ManifestEdgeRecord(source_id=i, target_id=i + 1, probability=1.0)
        for i in range(n_pools - 1)
    ]
    return PolicyManifest(
        format_version=4,
        novomodelo_version="0.1.0",
        created_at="2025-01-01T00:00:00Z",
        num_stages=n_stages,
        n_pools=n_pools,
        completed_iterations=10,
        nodes=tuple(nodes),
        edges=tuple(edges),
    )


def _make_slots(
    n_hydros: int, entity_ids: tuple[int, ...] | None = None
) -> tuple[EntitySlotRecord, ...]:
    """Storage slots only (no GNL), for hydro ids 101..100+n unless *entity_ids* says."""
    sentinel = -2147483648
    ids = entity_ids if entity_ids is not None else tuple(range(101, 101 + n_hydros))
    return tuple(
        EntitySlotRecord(
            entity_type=0,
            entity_id=entity_id,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=sentinel,
            interval_end=sentinel,
        )
        for entity_id in ids
    )


def _make_pools_dict(n_stages: int = 3) -> dict[int, StageCutPool]:
    """Create the trunk pools; the terminal pool 3 is never selected."""
    slots = _make_slots(3)
    # 3 trunk pools for stages 0, 1, 2 (terminal pool 3 not included)
    return {i: _make_pool(i, i, i, slots, n_pieces=5) for i in range(n_stages)}


class TestPipelineIntegration:
    """Integration tests for the full export pipeline."""

    @pytest.fixture
    def mock_manifest(self) -> PolicyManifest:
        """Create a mock policy manifest."""
        return _make_manifest(n_stages=3, n_pools=4)

    @pytest.fixture
    def mock_pools(self) -> dict[int, StageCutPool]:
        """Create mock pools for testing (without terminal)."""
        return _make_pools_dict(n_stages=3)

    def test_export_produces_files(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
    ) -> None:
        """Test that export produces expected files."""
        output_dir = tmp_path / "dessem_fcf"

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
            )

            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        assert result == 0
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert (output_dir / "export_manifest.json").exists()

    def test_warm_start_cuts_are_not_written(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        tmp_path: Path,
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        slots = _make_slots(3)
        pools = {
            i: _make_pool(i, i, i, slots, n_pieces=5, warm_start=1) for i in range(3)
        }

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(mock_manifest, pools)
            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 0
        # 3 pools x (5 populated - 1 warm-start) cuts, plus the trailing record.
        cuts_written = 3 * 4 + 1
        assert (output_dir / "cortdeco.rv0").stat().st_size == (
            cuts_written * TAMANHO_CORTE
        )

    def test_records_carry_deck_codes_and_downstream_positions(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
    ) -> None:
        # The synthetic cascade sends UHE_B and UHE_C into UHE_A, the first plant.
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)
            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 0
        mapcut = read_mapcut(output_dir / "mapcut.rv0")
        assert mapcut.codigos_uhes == (101, 102, 103)
        assert mapcut.codigos_uhes_jusante == (0, 1, 1)
        assert mapcut.lag_meses_gnl == (3,)

    def test_plant_records_follow_slot_order_not_id_order(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        tmp_path: Path,
    ) -> None:
        # novomodelo orders plants by start date before id, so slots can run 3, 1, 2.
        slots = _make_slots(3, entity_ids=(103, 101, 102))
        pools = {i: _make_pool(i, i, i, slots, n_pieces=5) for i in range(3)}
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(mock_manifest, pools)
            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 0
        mapcut = read_mapcut(output_dir / "mapcut.rv0")
        assert mapcut.codigos_uhes == (103, 101, 102)
        # UHE_C and UHE_B drain into UHE_A, now the second plant.
        assert mapcut.codigos_uhes_jusante == (2, 0, 2)

    @pytest.mark.parametrize(
        ("hydros", "match"),
        [
            pytest.param(
                {
                    101: SourceHydro(code=101, name="UHE_A"),
                    102: SourceHydro(code=102, name="UHE_B"),
                },
                "the deck converts 2 hydro plants and the case holds 3",
                id="plant-set",
            ),
            pytest.param(
                {
                    101: SourceHydro(code=101, name="UHE_A"),
                    102: SourceHydro(code=102, name="UHE_X"),
                    103: SourceHydro(code=103, name="UHE_C"),
                },
                r"names only the deck holds: \['UHE_X'\]",
                id="plant-name",
            ),
        ],
    )
    def test_deck_other_than_the_source_fails_the_export(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
        hydros: dict[int, SourceHydro],
        match: str,
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        wrong_deck = replace(
            synthetic_source,
            hydros=hydros,
            names=replace(
                synthetic_source.names,
                hydros={hydro_id: hydro.name for hydro_id, hydro in hydros.items()},
            ),
        )

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)
            with pytest.raises(CaseIdentityError, match=match):
                run_export(
                    case_dir=synthetic_case_dir,
                    source=wrong_deck,
                    output_dir=output_dir,
                    settings=ExportSettings(),
                )

        assert not (output_dir / "mapcut.rv0").exists()
        manifest = json.loads(
            (output_dir / "export_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == "failed"

    def test_manifest_contains_metadata(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
    ) -> None:
        """Test that export manifest contains required metadata."""
        output_dir = tmp_path / "dessem_fcf"

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
            )

            run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        manifest_path = output_dir / "export_manifest.json"
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

        assert manifest["status"] == "ok"
        assert manifest["revision"] == "rv0"
        assert manifest["source_path"] == str(synthetic_source.directory.resolve())
        assert "premises" in manifest
        assert len(manifest["premises"]) == 25
        assert "outputs" in manifest
        assert "mapcut" in manifest["outputs"]
        assert "cortdeco" in manifest["outputs"]

    def test_eco_csvs_created(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
    ) -> None:
        """Test that ECO CSVs are created when emit_audit_csv is True."""
        output_dir = tmp_path / "dessem_fcf"

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
                emit_audit_csv=True,
            )

            run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        eco_dir = output_dir / "eco"
        assert eco_dir.exists()
        # At least one ECO CSV should exist
        csv_files = list(eco_dir.glob("*.csv"))
        assert len(csv_files) > 0

    def test_content_csvs_created(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        mock_manifest: PolicyManifest,
        mock_pools: dict[int, StageCutPool],
        tmp_path: Path,
    ) -> None:
        """Test that content CSVs are created when emit_audit_csv is True."""
        output_dir = tmp_path / "dessem_fcf"

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
                emit_audit_csv=True,
            )

            run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        content_dir = output_dir / "content"
        assert content_dir.exists()
        assert (content_dir / "mapcut_content.csv").exists()
        assert (content_dir / "cortdeco_content.csv").exists()


def _bucket(start: int, end: int) -> EntitySlotRecord:
    return EntitySlotRecord(
        entity_type=3,
        entity_id=101,
        subindex=0,
        was_active=True,
        reference_date=UNDATED,
        interval_start=start,
        interval_end=end,
    )


def _anticipated(
    thermal_id: int, subindex: int, start: int, end: int
) -> EntitySlotRecord:
    return EntitySlotRecord(
        entity_type=ENTITY_TYPE_ANTICIPATED_THERMAL,
        entity_id=thermal_id,
        subindex=subindex,
        was_active=True,
        reference_date=UNDATED,
        interval_start=start,
        interval_end=end,
    )


def _travel_time_pools(
    *extra_slots: EntitySlotRecord,
    zero_columns: tuple[int, ...] = (),
    storage_ids: tuple[int, ...] | None = None,
) -> dict[int, StageCutPool]:
    # Each pool's two buckets are the two weeks after its stage ends.
    bucket_dates = (20260108, 20260115, 20260122, 20260129, 20260205)
    return {
        stage: _make_pool(
            stage,
            stage,
            stage,
            _make_slots(3, entity_ids=storage_ids)
            + (
                _bucket(bucket_dates[stage], bucket_dates[stage + 1]),
                _bucket(bucket_dates[stage + 1], bucket_dates[stage + 2]),
            )
            + extra_slots,
            n_pieces=5,
            zero_columns=zero_columns,
        )
        for stage in range(3)
    }


def _export_travel_time(
    case_dir: Path, source: SourceDeck, output_dir: Path, pools: dict[int, StageCutPool]
) -> tuple[int, list[dx.Diagnostic]]:
    with (
        patch("novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy") as read,
        dx.collect() as diagnostics,
    ):
        read.return_value = PolicyCheckpoint(_make_manifest(), pools)
        result = run_export(
            case_dir=case_dir,
            source=replace(source, travel_time_codes=(102,)),
            output_dir=output_dir,
            settings=ExportSettings(emit_audit_csv=True),
        )
    return result, list(diagnostics)


class TestTravelTimeExport:
    """UHE_B's water reaches UHE_A 240 h after release, on weekly stages."""

    @pytest.fixture
    def exported(
        self, travel_time_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> tuple[Path, list[str]]:
        output_dir = tmp_path / "dessem_fcf"
        result, diagnostics = _export_travel_time(
            travel_time_case_dir, synthetic_source, output_dir, _travel_time_pools()
        )

        assert result == 0
        return output_dir, [diagnostic.code for diagnostic in diagnostics]

    def test_mapcut_declares_the_plant_and_its_stage_lags(
        self, exported: tuple[Path, list[str]]
    ) -> None:
        output_dir, codes = exported
        mapcut, _ = cross_check_pair(
            output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
        )

        assert mapcut.codigos_uhes_tempo_viagem == (102,)
        assert mapcut.travel_time_records[0].numero_horas == 240
        assert mapcut.travel_time_lags == (2, 2, 2)
        assert "dessem-fcf-travel-time-exported" in codes

    def test_each_release_takes_the_buckets_it_arrives_in(
        self, exported: tuple[Path, list[str]]
    ) -> None:
        # The stage's release arrives 96 h into the first bucket and 72 h into
        # the second; the release before it has 72 h left in the first.
        output_dir, _ = exported
        _, cortdeco = cross_check_pair(
            output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
        )

        for cut in cortdeco.cuts:
            piece = round(cut.rhs) - 1
            first, second = 103.0 + piece, 104.0 + piece
            np.testing.assert_allclose(
                cut.pi_qdefp,
                [(96 * first + 72 * second) / 168 / 1000, 72 * first / 168 / 1000],
            )

    def test_content_csvs_mirror_the_travel_time_records(
        self, exported: tuple[Path, list[str]]
    ) -> None:
        output_dir, _ = exported
        content = output_dir / "content"
        cortdeco_header = (
            (content / "cortdeco_content.csv")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        mapcut_rows = (
            (content / "mapcut_content.csv").read_text(encoding="utf-8").splitlines()
        )

        assert "pi_qdefp_uhe102_lag0,pi_qdefp_uhe102_lag1,pi_gnl" in cortdeco_header
        assert "20,reg7_travel_time,1,codigo_usina,0,102" in mapcut_rows
        assert "20,reg7_travel_time,1,numero_horas,1,240" in mapcut_rows
        assert "21,reg8_travel_time,1,indice_lag,0,1" in mapcut_rows

    def test_undated_buckets_are_skipped(
        self, travel_time_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _travel_time_pools(_bucket(UNDATED, UNDATED), zero_columns=(5,))

        result, diagnostics = _export_travel_time(
            travel_time_case_dir, synthetic_source, tmp_path / "dessem_fcf", pools
        )

        assert result == 0
        codes = [d.code for d in diagnostics]
        assert "dessem-fcf-undated-buckets-priced" not in codes
        info = next(
            d for d in diagnostics if d.code == "dessem-fcf-travel-time-exported"
        )
        assert any("no arrival window" in note for note in info.notes)
        _, cortdeco = cross_check_pair(
            tmp_path / "dessem_fcf" / "mapcut.rv0",
            tmp_path / "dessem_fcf" / "cortdeco.rv0",
        )
        for cut in cortdeco.cuts:
            piece = round(cut.rhs) - 1
            first, second = 103.0 + piece, 104.0 + piece
            np.testing.assert_allclose(
                cut.pi_qdefp,
                [(96 * first + 72 * second) / 168 / 1000, 72 * first / 168 / 1000],
            )

    def test_coefficients_on_undated_buckets_are_dropped_with_a_warning(
        self, travel_time_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _travel_time_pools(_bucket(UNDATED, UNDATED))

        result, diagnostics = _export_travel_time(
            travel_time_case_dir, synthetic_source, tmp_path / "dessem_fcf", pools
        )

        assert result == 0
        warning = next(
            d for d in diagnostics if d.code == "dessem-fcf-undated-buckets-priced"
        )
        assert warning.severity is dx.Severity.WARNING
        assert warning.title.endswith("(15)")  # 3 pools x 5 cuts x 1 bucket
        assert "Pool 0: 5 coefficients on 1 undated bucket." in warning.notes

    def test_undated_bucket_warning_has_no_repo_internal_references(
        self, travel_time_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _travel_time_pools(_bucket(UNDATED, UNDATED))

        _, diagnostics = _export_travel_time(
            travel_time_case_dir, synthetic_source, tmp_path / "dessem_fcf", pools
        )

        warning = next(
            d for d in diagnostics if d.code == "dessem-fcf-undated-buckets-priced"
        )
        text = " ".join([warning.summary, *warning.notes, warning.remediation or ""])
        for leak in ("docs/", "plans/", "~/git", "ticket-", "epic-", ".py", "::"):
            assert leak not in text
        # A bare "_" would trip on pi_qdefp, a cortdeco field users meet.
        assert not re.search(r"(?<![A-Za-z0-9])_[a-z]", text)


_DELIVERY_MISSING = "dessem-fcf-gnl-delivery-missing"
_NO_SLOT = "no slot decided in the first stage"
_SHORT_LEAD = "lead time shorter than the first stage"
_FIRST_STAGE = "2026-01-01 to 2026-01-08"
# The first stage starts on 2026-01-01, so a lead of 1512 h (63 days) commits
# there the delivery of the week from 2026-03-05.
_DECIDED_DELIVERY = (20260305, 20260312)
_COMMANDED_DELIVERY = (20260108, 20260115)


def _rewrite_gnl_lead(case_dir: Path, lead_time_hours: float | None) -> None:
    """Set GNL_A's lead time in `thermals.json`, or make it a non-GNL thermal without commitment windows."""
    path = case_dir / "system" / "thermals.json"
    thermals = json.loads(path.read_text(encoding="utf-8"))
    gnl_a = next(t for t in thermals["thermals"] if t["name"] == "GNL_A")
    if lead_time_hours is None:
        del gnl_a["anticipated_config"]
        conditions_path = case_dir / "initial_conditions.json"
        conditions = json.loads(conditions_path.read_text(encoding="utf-8"))
        conditions["past_anticipated_commitments"] = [
            window
            for window in conditions["past_anticipated_commitments"]
            if window["thermal_id"] != gnl_a["id"]
        ]
        conditions_path.write_text(json.dumps(conditions), encoding="utf-8")
    else:
        gnl_a["anticipated_config"]["lead_time_hours"] = lead_time_hours
    path.write_text(json.dumps(thermals), encoding="utf-8")


def _keep_first_stage(case_dir: Path) -> None:
    path = case_dir / "stages.json"
    stages = json.loads(path.read_text(encoding="utf-8"))
    stages["stages"] = stages["stages"][:1]
    path.write_text(json.dumps(stages), encoding="utf-8")


class TestGnlDeliverySelection:
    """Each GNL plant's slot for the delivery decided in the first stage, found before any write."""

    @staticmethod
    def _pools(*slots: EntitySlotRecord) -> dict[int, StageCutPool]:
        return {
            stage: _make_pool(stage, stage, stage, _make_slots(3) + slots, n_pieces=5)
            for stage in range(3)
        }

    @staticmethod
    def _export(
        case_dir: Path,
        source: SourceDeck,
        output_dir: Path,
        pools: dict[int, StageCutPool],
        manifest: PolicyManifest | None = None,
    ) -> tuple[int, list[dx.Diagnostic]]:
        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            dx.collect() as diagnostics,
        ):
            read.return_value = PolicyCheckpoint(manifest or _make_manifest(), pools)
            result = run_export(
                case_dir=case_dir,
                source=source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )
        return result, diagnostics

    @staticmethod
    def _missing(diagnostics: list[dx.Diagnostic]) -> list[dx.Diagnostic]:
        return [d for d in diagnostics if d.code == _DELIVERY_MISSING]

    def test_plant_without_a_slot_is_listed_with_the_no_slot_cause(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = self._export(
            synthetic_case_dir, synthetic_source, tmp_path, _make_pools_dict()
        )

        assert result == 0
        (missing,) = self._missing(diagnostics)
        assert missing.severity == dx.Severity.WARNING
        assert missing.table is not None
        assert missing.table.rows == [[86, "GNL_A", _FIRST_STAGE, 1512.0, _NO_SLOT]]
        assert len(missing.notes) == 1

    @pytest.mark.parametrize(
        ("lead_time_hours", "cause"),
        [
            pytest.param(24.0, _SHORT_LEAD, id="shorter-than-the-first-stage"),
            pytest.param(168.0, _NO_SLOT, id="equal-to-the-first-stage"),
        ],
    )
    def test_lead_time_against_the_first_stage_decides_the_cause(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        lead_time_hours: float,
        cause: str,
    ) -> None:
        _rewrite_gnl_lead(synthetic_case_dir, lead_time_hours)

        result, diagnostics = self._export(
            synthetic_case_dir, synthetic_source, tmp_path, _make_pools_dict()
        )

        assert result == 0
        (missing,) = self._missing(diagnostics)
        assert missing.severity == dx.Severity.WARNING
        assert missing.table is not None
        assert missing.table.rows == [
            [86, "GNL_A", _FIRST_STAGE, lead_time_hours, cause]
        ]
        assert len(missing.notes) == 1

    def test_note_follows_the_cause(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        notes = {}
        for lead_time_hours in (24.0, 1512.0):
            _rewrite_gnl_lead(synthetic_case_dir, lead_time_hours)
            _, diagnostics = self._export(
                synthetic_case_dir,
                synthetic_source,
                tmp_path / str(lead_time_hours),
                _make_pools_dict(),
            )
            (missing,) = self._missing(diagnostics)
            notes[lead_time_hours] = missing.notes

        assert notes[24.0] != notes[1512.0]

    def test_every_plant_with_its_slot_emits_no_warning(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = self._pools(
            _anticipated(100, 0, *_DECIDED_DELIVERY),
            _anticipated(102, 0, *_DECIDED_DELIVERY),
        )

        result, diagnostics = self._export(gnl_case_dir, gnl_source, tmp_path, pools)

        assert result == 0
        assert self._missing(diagnostics) == []

    @pytest.mark.parametrize(
        "slots",
        [
            pytest.param(
                (
                    _anticipated(100, 0, *_DECIDED_DELIVERY),
                    _anticipated(100, 1, *_DECIDED_DELIVERY),
                    _anticipated(102, 0, *_DECIDED_DELIVERY),
                ),
                id="two-slots-for-one-delivery",
            ),
            pytest.param(
                (
                    _anticipated(100, 0, 20260305, 20260308),
                    _anticipated(100, 1, 20260308, 20260312),
                    _anticipated(102, 0, *_DECIDED_DELIVERY),
                ),
                id="one-delivery-split-over-two-slots",
            ),
        ],
    )
    def test_ambiguous_delivery_fails_the_export_before_any_write(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        tmp_path: Path,
        slots: tuple[EntitySlotRecord, ...],
    ) -> None:
        result, diagnostics = self._export(
            gnl_case_dir, gnl_source, tmp_path, self._pools(*slots)
        )

        assert result == 1
        assert [d.code for d in diagnostics].count("dessem-fcf-export-failed") == 1
        manifest = json.loads(
            (tmp_path / "export_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "validate premises"
        assert not (tmp_path / "mapcut.rv0").exists()
        assert not (tmp_path / "cortdeco.rv0").exists()

    def test_a_slot_later_than_the_decided_one_stops_the_export_before_any_write(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = self._pools(
            _anticipated(100, 0, *_DECIDED_DELIVERY),
            _anticipated(100, 1, 20260312, 20260319),
            _anticipated(102, 0, *_DECIDED_DELIVERY),
        )

        with pytest.raises(
            StaleRunOutputError,
            match=r"thermal 100 \(GNL_A\).*later than the slot decided",
        ) as raised:
            self._export(gnl_case_dir, gnl_source, tmp_path, pools)

        diagnostic = diagnostic_from_exception(raised.value, context="Export")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation == (
            "Run novomodelo on the case again, then run this command again."
        )
        manifest = json.loads(
            (tmp_path / "export_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "validate premises"
        assert not (tmp_path / "mapcut.rv0").exists()
        assert not (tmp_path / "cortdeco.rv0").exists()

    def test_single_stage_case_with_gnl_exports(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _keep_first_stage(synthetic_case_dir)

        result, diagnostics = self._export(
            synthetic_case_dir,
            synthetic_source,
            tmp_path,
            {0: _make_pool(0, 0, 0, _make_slots(3), n_pieces=5)},
            _make_manifest(n_stages=1, n_pools=2),
        )

        assert result == 0
        assert "dessem-fcf-export-failed" not in [d.code for d in diagnostics]

    def test_single_stage_case_without_gnl_still_exports(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _keep_first_stage(synthetic_case_dir)
        _rewrite_gnl_lead(synthetic_case_dir, None)

        result, diagnostics = self._export(
            synthetic_case_dir,
            replace(synthetic_source, gnl_thermals=()),
            tmp_path,
            {0: _make_pool(0, 0, 0, _make_slots(3), n_pieces=5)},
            _make_manifest(n_stages=1, n_pools=2),
        )

        assert result == 0
        assert self._missing(diagnostics) == []


_MAPPER_LOGGER = "novomodelo_bridge.dessem.exporters.fcf.core.mapper"

# Positions 3-6: thermal 100's slot decided in the first stage is position 3 and
# thermal 102's is position 6; positions 4 and 5 are deliveries already commanded.
_GNL_SLOTS = _make_slots(3) + (
    _anticipated(100, 0, *_DECIDED_DELIVERY),
    _anticipated(100, 1, *_COMMANDED_DELIVERY),
    _anticipated(102, 0, *_COMMANDED_DELIVERY),
    _anticipated(102, 2, *_DECIDED_DELIVERY),
)


def _gnl_coefficients(piece: int) -> NDArray[np.float64]:
    """Piece *piece*: storage, then -(200 + piece) and -(150 + piece) R$/MWh x 168 h."""
    coefficients = np.array(
        [100.0 + piece + j for j in range(3)]
        + [-33600.0 - 168 * piece, -50400.0, -8400.0, -25200.0 - 168 * piece]
    )
    coefficients.setflags(write=False)
    return coefficients


def _gnl_pool(
    pool_id: int,
    slots: tuple[EntitySlotRecord, ...],
    coefficients: Sequence[NDArray[np.float64]],
) -> StageCutPool:
    """A pool at stage *pool_id* with one piece per coefficient vector."""
    pieces = tuple(
        AffinePieceRecord(
            slot_index=k,
            iteration=k + 1,
            forward_pass_index=k,
            intercept=1000.0 * (k + 1),
            coefficients=vector,
            is_active=True,
        )
        for k, vector in enumerate(coefficients)
    )
    pool = _make_pool(pool_id, pool_id, pool_id, slots, n_pieces=len(pieces))
    return replace(pool, pieces=pieces)


class TestGnlExport:
    """Only node 0's cuts carry GNL, in R$/MWh, at the delivery decided in the first stage."""

    @pytest.fixture
    def exported(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> tuple[CortdecoContents, list[str]]:
        pools = {
            pool_id: _gnl_pool(
                pool_id, _GNL_SLOTS, [_gnl_coefficients(k) for k in range(5)]
            )
            for pool_id in range(3)
        }
        output_dir = tmp_path / "dessem_fcf"
        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            caplog.at_level(logging.INFO, logger=_MAPPER_LOGGER),
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), pools)
            result = run_export(
                case_dir=gnl_case_dir,
                source=gnl_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 0
        _, cortdeco = cross_check_pair(
            output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
        )
        drops = [
            message
            for record in caplog.records
            if (message := record.getMessage()).startswith("premise P14 drops")
        ]
        return cortdeco, drops

    def test_first_node_cuts_carry_the_delivery_coefficients_in_r_per_mwh(
        self, exported: tuple[CortdecoContents, list[str]]
    ) -> None:
        cortdeco, _ = exported

        first_node = [
            cut
            for cut in cortdeco.cuts
            if not cut.is_extra_record
            and node_and_iteration(cut.record_index, 3)[0] == 0
        ]

        assert len(first_node) == 5
        for cut in first_node:
            piece = round(cut.rhs) - 1
            expected = np.zeros(18)
            expected[0:3] = 200 + piece
            expected[9:12] = 150 + piece
            assert cut.pi_gnl.tolist() == expected.tolist()

    def test_each_plant_is_divided_by_the_hours_of_its_own_slot(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        scenario = _GnlScenario(slots=_LONGER_GNL_B_SLOTS, gnl_b_lead_time_hours=1344.0)

        result, diagnostics = _export_gnl(gnl_case_dir, gnl_source, tmp_path, scenario)

        assert result == 0
        (exported,) = _with_code(diagnostics, _EXPORTED)
        assert exported.table is not None
        assert exported.table.rows == [
            _GNL_A_ROW,
            [87, "GNL_B", 3, "2026-02-19 to 2026-03-05", 336.0, 75.0, 77.0],
        ]

    def test_later_nodes_and_the_extra_record_carry_zeros(
        self, exported: tuple[CortdecoContents, list[str]]
    ) -> None:
        cortdeco, _ = exported

        later = [
            cut
            for cut in cortdeco.cuts
            if cut.is_extra_record or node_and_iteration(cut.record_index, 3)[0] > 0
        ]

        assert len(later) == 11
        assert all(cut.pi_gnl.tolist() == [0.0] * 18 for cut in later)

    def test_decoy_slots_never_reach_the_file(
        self, exported: tuple[CortdecoContents, list[str]]
    ) -> None:
        cortdeco, _ = exported

        written = np.concatenate([cut.pi_gnl for cut in cortdeco.cuts])

        assert not np.isin([300.0, 50.0], written).any()

    def test_drop_count_is_logged_once_with_its_per_pool_breakdown(
        self, exported: tuple[CortdecoContents, list[str]]
    ) -> None:
        _, drops = exported

        assert drops == [
            "premise P14 drops 50 anticipated-thermal coefficients: "
            "pool 0=10, pool 1=20, pool 2=20"
        ]


_EXPORTED = "dessem-fcf-gnl-coefficients-exported"
_RETIRED_ZERO = "dessem-fcf-gnl-coefficient-zero"
_REPEATED = "dessem-fcf-gnl-submarket-repeated"
_ZEROED = "dessem-fcf-gnl-coefficients-zeroed"
_COMMITTED = "dessem-fcf-gnl-committed-cost-exported"
_GNL_A_ROW = [86, "GNL_A", 1, "2026-03-05 to 2026-03-12", 168.0, 200.0, 204.0]
_GNL_B_ROW = [87, "GNL_B", 3, "2026-03-05 to 2026-03-12", 168.0, 150.0, 154.0]
_REPOSITORY_TOKENS = (
    "docs/",
    "plans/",
    "~/git",
    "ticket-",
    "epic-",
    "src/",
    ".py",
    "TRACKED",
    "C24",
)

# Thermal 102's two slots, positions 5 and 6 of `_GNL_SLOTS`, lose their dates.
_UNDATED_GNL_B_SLOTS = _GNL_SLOTS[:5] + tuple(
    replace(slot, interval_start=UNDATED, interval_end=UNDATED)
    for slot in _GNL_SLOTS[5:]
)

# With a lead of 1344 h, thermal 102's delivery decided in the first stage is the
# fortnight ending on 2026-03-05, twice the length of the stage.
_LONGER_GNL_B_SLOTS = _GNL_SLOTS[:6] + (_anticipated(102, 2, 20260219, 20260305),)


@dataclass(frozen=True)
class _GnlScenario:
    """One export of `TestGnlExport`'s inputs, with GNL_B and its policy edited."""

    slots: tuple[EntitySlotRecord, ...] = _GNL_SLOTS
    zero_gnl_b_in_first_cut: bool = False
    gnl_b_bus: int = 3
    gnl_b_lead_time_hours: float = 1512.0


def _edit_gnl_b(case_dir: Path, *, bus_id: int, lead_time_hours: float) -> None:
    path = case_dir / "system" / "thermals.json"
    thermals = json.loads(path.read_text(encoding="utf-8"))
    gnl_b = next(t for t in thermals["thermals"] if t["name"] == "GNL_B")
    gnl_b["bus_id"] = bus_id
    gnl_b["anticipated_config"]["lead_time_hours"] = lead_time_hours
    path.write_text(json.dumps(thermals), encoding="utf-8")


def _run_export_on_policy(
    case_dir: Path,
    source: SourceDeck,
    output_dir: Path,
    pools: dict[int, StageCutPool],
    manifest: PolicyManifest,
    *,
    emit_audit_csv: bool = False,
    on_phase: Callable[[str], None] | None = None,
) -> tuple[int, list[dx.Diagnostic]]:
    with (
        patch("novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy") as read,
        dx.collect() as diagnostics,
    ):
        read.return_value = PolicyCheckpoint(manifest, pools)
        result = run_export(
            case_dir=case_dir,
            source=source,
            output_dir=output_dir,
            settings=ExportSettings(emit_audit_csv=emit_audit_csv),
            on_phase=on_phase,
        )
    return result, diagnostics


def _export_gnl(
    case_dir: Path,
    source: SourceDeck,
    output_dir: Path,
    scenario: _GnlScenario,
) -> tuple[int, list[dx.Diagnostic]]:
    _edit_gnl_b(
        case_dir,
        bus_id=scenario.gnl_b_bus,
        lead_time_hours=scenario.gnl_b_lead_time_hours,
    )
    vectors = [_gnl_coefficients(k) for k in range(5)]
    if scenario.zero_gnl_b_in_first_cut:
        zeroed = vectors[0].copy()
        zeroed[6] = 0.0
        zeroed.setflags(write=False)
        vectors[0] = zeroed
    pools = {
        pool_id: _gnl_pool(pool_id, scenario.slots, vectors) for pool_id in range(3)
    }
    return _run_export_on_policy(
        case_dir,
        source,
        output_dir,
        pools,
        _make_manifest(),
    )


def _with_code(diagnostics: list[dx.Diagnostic], code: str) -> list[dx.Diagnostic]:
    return [d for d in diagnostics if d.code == code]


#: The ids a case converted before ids took the deck's codes gives the
#: entities of `gnl_case_dir`: hydros and buses by position in ascending code
#: order, the transhipment bus last, and the GNL plants after the other thermals.
_POSITION_HYDRO_IDS = {101: 0, 102: 1, 103: 2}
_POSITION_THERMAL_IDS = {101: 0, 100: 1, 102: 2}
_POSITION_BUS_IDS = {1: 0, 2: 1, 3: 2, 4: 3, 11: 4, 6: 5}


def _renumber_by_position(case_dir: Path) -> None:
    def rewrite(relative: str, edit: Any) -> None:
        path = case_dir / relative
        document = json.loads(path.read_text(encoding="utf-8"))
        edit(document)
        path.write_text(json.dumps(document), encoding="utf-8")

    def hydros(document: dict[str, Any]) -> None:
        for hydro in document["hydros"]:
            hydro["id"] = _POSITION_HYDRO_IDS[hydro["id"]]
            if hydro["downstream_id"] is not None:
                hydro["downstream_id"] = _POSITION_HYDRO_IDS[hydro["downstream_id"]]

    def thermals(document: dict[str, Any]) -> None:
        for thermal in document["thermals"]:
            thermal["id"] = _POSITION_THERMAL_IDS[thermal["id"]]
            thermal["bus_id"] = _POSITION_BUS_IDS[thermal["bus_id"]]

    def buses(document: dict[str, Any]) -> None:
        for bus in document["buses"]:
            bus["id"] = _POSITION_BUS_IDS[bus["id"]]

    def commitments(document: dict[str, Any]) -> None:
        for window in document["past_anticipated_commitments"]:
            window["thermal_id"] = _POSITION_THERMAL_IDS[window["thermal_id"]]

    rewrite("system/hydros.json", hydros)
    rewrite("system/thermals.json", thermals)
    rewrite("system/buses.json", buses)
    rewrite("initial_conditions.json", commitments)


def _slots_by_position(
    slots: tuple[EntitySlotRecord, ...],
) -> tuple[EntitySlotRecord, ...]:
    return tuple(
        replace(
            slot,
            entity_id=(
                _POSITION_THERMAL_IDS
                if slot.entity_type == ENTITY_TYPE_ANTICIPATED_THERMAL
                else _POSITION_HYDRO_IDS
            )[slot.entity_id],
        )
        for slot in slots
    )


def _written_files(output_dir: Path) -> dict[str, bytes]:
    return {
        path.relative_to(output_dir).as_posix(): path.read_bytes()
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "export_manifest.json"
    }


def _without_header(content: bytes) -> bytes:
    return content.split(b"\n", 1)[1]


class TestStalePolicy:
    """A policy written before the case was converted again is refused as a
    stale run output, with the remedy of running novomodelo again."""

    def test_a_policy_of_other_hydros_is_refused_before_any_write(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        stale = _make_slots(3, entity_ids=(0, 1, 2))
        pools = {i: _make_pool(i, i, i, stale, n_pieces=5) for i in range(3)}

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            pytest.raises(StaleRunOutputError) as raised,
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), pools)
            run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert "earlier conversion of the case" in str(raised.value)
        assert "only in the policy: [0, 1, 2]" in str(raised.value)
        diagnostic = diagnostic_from_exception(raised.value, context="Export")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation == (
            "Run novomodelo on the case again, then run this command again."
        )
        assert not (output_dir / "mapcut.rv0").exists()
        assert not (output_dir / "cortdeco.rv0").exists()


class TestCaseNumberedByPosition:
    """A case converted before ids took the deck's codes exports the same
    files as the case numbered by code: the export pairs the deck and the case
    by name."""

    @staticmethod
    def _export(
        case_dir: Path, source: SourceDeck, output_dir: Path, *, by_position: bool
    ) -> tuple[int, list[dx.Diagnostic]]:
        slots = _slots_by_position(_GNL_SLOTS) if by_position else _GNL_SLOTS
        pools = {
            pool_id: _gnl_pool(pool_id, slots, [_gnl_coefficients(k) for k in range(5)])
            for pool_id in range(3)
        }
        return _run_export_on_policy(
            case_dir, source, output_dir, pools, _make_manifest(), emit_audit_csv=True
        )

    @pytest.fixture
    def exports(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> tuple[Path, Path, list[dx.Diagnostic], list[dx.Diagnostic]]:
        by_code_dir = tmp_path / "by_code"
        by_position_dir = tmp_path / "by_position"
        code_result, code_diagnostics = self._export(
            gnl_case_dir, gnl_source, by_code_dir, by_position=False
        )
        _renumber_by_position(gnl_case_dir)
        position_result, position_diagnostics = self._export(
            gnl_case_dir, gnl_source, by_position_dir, by_position=True
        )
        assert (code_result, position_result) == (0, 0)
        return by_code_dir, by_position_dir, code_diagnostics, position_diagnostics

    def test_the_dessem_files_are_byte_for_byte_the_same(
        self, exports: tuple[Path, Path, list[dx.Diagnostic], list[dx.Diagnostic]]
    ) -> None:
        by_code_dir, by_position_dir, _, _ = exports

        by_code = _written_files(by_code_dir)
        by_position = _written_files(by_position_dir)

        assert by_position.keys() == by_code.keys()
        dessem_files = [name for name in by_code if not name.startswith("eco/")]
        assert {"mapcut.rv0", "cortdeco.rv0"} <= set(dessem_files)
        for name in dessem_files:
            assert by_position[name] == by_code[name], name

    def test_the_raw_cut_audit_differs_only_in_the_case_ids_of_its_header(
        self, exports: tuple[Path, Path, list[dx.Diagnostic], list[dx.Diagnostic]]
    ) -> None:
        by_code_dir, by_position_dir, _, _ = exports

        by_code = _written_files(by_code_dir)
        by_position = _written_files(by_position_dir)

        audits = [name for name in by_code if name.startswith("eco/")]
        assert audits
        for name in audits:
            assert _without_header(by_position[name]) == _without_header(by_code[name])
        header = by_position[audits[0]].split(b"\n", 1)[0].decode()
        assert "storage_h0,storage_h1,storage_h2" in header

    def test_the_mapcut_carries_the_deck_codes(
        self, exports: tuple[Path, Path, list[dx.Diagnostic], list[dx.Diagnostic]]
    ) -> None:
        _, by_position_dir, _, _ = exports

        mapcut = read_mapcut(by_position_dir / "mapcut.rv0")

        assert mapcut.codigos_uhes == (101, 102, 103)
        assert mapcut.codigos_uhes_jusante == (0, 1, 1)

    def test_the_gnl_rows_name_the_deck_codes_and_submarkets(
        self, exports: tuple[Path, Path, list[dx.Diagnostic], list[dx.Diagnostic]]
    ) -> None:
        _, _, code_diagnostics, position_diagnostics = exports

        (exported,) = _with_code(position_diagnostics, _EXPORTED)

        assert exported.table is not None
        assert exported.table.rows == [_GNL_A_ROW, _GNL_B_ROW]
        assert [(d.code, d.summary) for d in position_diagnostics] == [
            (d.code, d.summary) for d in code_diagnostics
        ]


class TestGnlDiagnostics:
    """The GNL export reports what the file holds, read back from the validated pair."""

    def test_exported_rows_are_read_back_from_the_file_with_the_drop_note(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, tmp_path, _GnlScenario()
        )

        assert result == 0
        (exported,) = _with_code(diagnostics, _EXPORTED)
        assert exported.severity == dx.Severity.INFO
        assert exported.category == "FCF export"
        assert exported.table is not None
        assert exported.table.columns == [
            "Code",
            "Name",
            "Submarket",
            "Delivery",
            "Hours",
            "Min R$/MWh",
            "Max R$/MWh",
        ]
        assert exported.table.rows == [_GNL_A_ROW, _GNL_B_ROW]
        drop_notes = [
            note
            for note in exported.notes
            if note.startswith("50 ") and "intercept" in note
        ]
        assert len(drop_notes) == 1
        assert {d.code for d in diagnostics}.isdisjoint(
            {_RETIRED_ZERO, _REPEATED, _ZEROED}
        )

    def test_no_drop_note_when_nothing_is_dropped(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        delivered = _GNL_SLOTS[:3] + (_GNL_SLOTS[3], _GNL_SLOTS[6])
        pools = {
            0: _gnl_pool(
                0,
                delivered,
                [_gnl_coefficients(k)[[0, 1, 2, 3, 6]] for k in range(5)],
            ),
            **{
                pool_id: _gnl_pool(
                    pool_id,
                    _make_slots(3),
                    [_gnl_coefficients(k)[:3] for k in range(5)],
                )
                for pool_id in (1, 2)
            },
        }
        result, diagnostics = _run_export_on_policy(
            gnl_case_dir, gnl_source, tmp_path, pools, _make_manifest()
        )

        assert result == 0
        (exported,) = _with_code(diagnostics, _EXPORTED)
        assert exported.table is not None
        assert exported.table.rows == [_GNL_A_ROW, _GNL_B_ROW]
        assert not any("not written" in note for note in exported.notes)

    def test_an_exact_zero_in_a_first_node_cut_is_written_unchanged_without_a_warning(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = _export_gnl(
            gnl_case_dir,
            gnl_source,
            tmp_path,
            _GnlScenario(zero_gnl_b_in_first_cut=True),
        )

        assert result == 0
        assert _with_code(diagnostics, _RETIRED_ZERO) == []
        (exported,) = _with_code(diagnostics, _EXPORTED)
        assert exported.table is not None
        assert exported.table.rows[1][5:] == [0.0, 154.0]

    def test_plants_sharing_a_submarket_are_listed_once(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, tmp_path, _GnlScenario(gnl_b_bus=1)
        )

        assert result == 0
        (repeated,) = _with_code(diagnostics, _REPEATED)
        assert repeated.severity == dx.Severity.WARNING
        assert repeated.table is not None
        assert repeated.table.columns == ["Submarket", "GNL plants"]
        assert repeated.table.rows == [[1, "86, 87"]]

    @pytest.mark.parametrize(
        ("lead_time_hours", "missing_row"),
        [
            pytest.param(
                1512.0, [87, "GNL_B", _FIRST_STAGE, 1512.0, _NO_SLOT], id="no-slot"
            ),
            pytest.param(
                24.0, [87, "GNL_B", _FIRST_STAGE, 24.0, _SHORT_LEAD], id="short-lead"
            ),
        ],
    )
    def test_a_plant_without_a_delivery_is_missing_not_zero(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        tmp_path: Path,
        lead_time_hours: float,
        missing_row: list[object],
    ) -> None:
        result, diagnostics = _export_gnl(
            gnl_case_dir,
            gnl_source,
            tmp_path,
            _GnlScenario(
                slots=_UNDATED_GNL_B_SLOTS, gnl_b_lead_time_hours=lead_time_hours
            ),
        )

        assert result == 0
        (exported,) = _with_code(diagnostics, _EXPORTED)
        assert exported.table is not None
        assert exported.table.rows == [_GNL_A_ROW]
        (missing,) = _with_code(diagnostics, _DELIVERY_MISSING)
        assert missing.table is not None
        assert missing.table.rows == [missing_row]

    @pytest.mark.parametrize(
        ("scenario", "code"),
        [
            pytest.param(_GnlScenario(), _EXPORTED, id="exported"),
            pytest.param(_GnlScenario(gnl_b_bus=1), _REPEATED, id="repeated"),
            pytest.param(
                _GnlScenario(slots=_UNDATED_GNL_B_SLOTS),
                _DELIVERY_MISSING,
                id="no-slot",
            ),
            pytest.param(
                _GnlScenario(slots=_UNDATED_GNL_B_SLOTS, gnl_b_lead_time_hours=24.0),
                _DELIVERY_MISSING,
                id="short-lead",
            ),
            pytest.param(_GnlScenario(), _COMMITTED, id="committed-cost"),
        ],
    )
    def test_gnl_diagnostics_hold_no_repository_internal_reference(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        tmp_path: Path,
        scenario: _GnlScenario,
        code: str,
    ) -> None:
        _, diagnostics = _export_gnl(gnl_case_dir, gnl_source, tmp_path, scenario)

        scanned = [d for d in diagnostics if d.code.startswith("dessem-fcf-gnl-")]
        assert code in {d.code for d in scanned}
        for diagnostic in scanned:
            text = json.dumps(diagnostic.to_dict())
            assert [t for t in _REPOSITORY_TOKENS if t in text] == []


_FEBRUARY_PATAMAR_MAJOR = tuple(
    hours for hours in FEBRUARY_BLOCK_HOURS for _ in ("GNL_A", "GNL_B")
)

#: infofcf.dat writes `DURPAT` hours at 2 decimals.
_FEBRUARY_DURPAT_HOURS = tuple(round(hours, 2) for hours in FEBRUARY_BLOCK_HOURS)


class TestGnlMapcutHours:
    """Reg 9 carries the cortesh.dat hours of the month after the study, whatever slot a GNL coefficient prices."""

    @pytest.fixture
    def exported_pair(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> tuple[Path, Path]:
        output_dir = tmp_path / "dessem_fcf"
        result, _ = _export_gnl(gnl_case_dir, gnl_source, output_dir, _GnlScenario())
        assert result == 0
        return output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"

    def test_reg9_trailing_block_is_the_month_after_the_study_patamar_major(
        self, exported_pair: tuple[Path, Path]
    ) -> None:
        mapcut, _ = cross_check_pair(*exported_pair)

        assert mapcut.gnl_trailing_block == _FEBRUARY_PATAMAR_MAJOR

    def test_a_cortesh_without_that_month_stops_the_export_before_any_write(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        source = replace(
            gnl_source,
            patamar_fractions={
                key: shares
                for key, shares in PATAMAR_FRACTIONS.items()
                if key != (2026, 2)
            },
        )
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _export_gnl(
            gnl_case_dir, source, output_dir, _GnlScenario()
        )

        assert result == 1
        [failure] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert "cortesh.dat gives no patamar durations for 2026-02" in failure.summary
        assert "Get the cortesh.dat that comes with those cuts." in failure.summary
        assert failure.notes == ["Failed step: validate premises"]
        assert not (output_dir / "mapcut.rv0").exists()

    def test_reg9_trailing_block_does_not_follow_a_slot_longer_than_the_stage(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        scenario = _GnlScenario(slots=_LONGER_GNL_B_SLOTS, gnl_b_lead_time_hours=1344.0)
        result, _ = _export_gnl(gnl_case_dir, gnl_source, output_dir, scenario)
        assert result == 0

        mapcut, _ = cross_check_pair(
            output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
        )

        assert mapcut.gnl_trailing_block == _FEBRUARY_PATAMAR_MAJOR

    def test_cross_check_refuses_a_reg9_patamar_count_that_disagrees_with_reg6(
        self, exported_pair: tuple[Path, Path]
    ) -> None:
        mapcut_path, cortdeco_path = exported_pair
        contents = read_mapcut(mapcut_path)
        ngnl = len(contents.codigos_submercados_gnl)
        with mapcut_path.open("r+b") as handle:
            handle.seek(contents.gnl_record_indices[0] * RECORD_SIZE + 4 + 8 * ngnl)
            handle.write(np.array([2], dtype="<i4").tobytes())

        with pytest.raises(LayoutError, match=r"patamares_gnl=\(2, 3\).*3 patamares"):
            cross_check_pair(mapcut_path, cortdeco_path)


class TestGnlCommittedCostExport:
    """Reg 10's last value is the cost of the GNL generation committed before the study."""

    def test_each_stage_carries_its_committed_cost_and_nothing_else(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        write_commitments(
            gnl_case_dir,
            weekly_windows(100, (10.0, 0.0, 0.0))
            + weekly_windows(102, (5.0, 20.0, 0.0)),
        )
        output_dir = tmp_path / "dessem_fcf"

        result, _ = _export_gnl(gnl_case_dir, gnl_source, output_dir, _GnlScenario())

        assert result == 0
        records = read_mapcut(output_dir / "mapcut.rv0").cost_records
        assert [record[5] for record in records] == [588.0, 1008.0, 0.0]
        assert all(record[1:5] == (0.0, 0.0, 0.0, 0.0) for record in records)


_SIGNALLED = "dessem-fcf-gnl-signalled-cost-exported"


class TestGnlSignalledCostExport:
    """Reg 10's signalled GNL cost prices infofcf.dat's GTERF past the study."""

    def test_the_last_stage_prices_gterf_over_the_second_month(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        synthetic_inputs: CaseInputs,
        tmp_path: Path,
    ) -> None:
        _simulate_gnl_case(
            gnl_case_dir, synthetic_inputs, lambda _scenario, thermal: thermal + 0.5
        )
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, output_dir, _GnlScenario()
        )

        assert result == 0
        records = read_mapcut(output_dir / "mapcut.rv0").cost_records
        # The study ends on 2026-01-22: February holds no delivery, March is priced whole.
        march = (100.5 * 200.0 + 102.5 * 300.0) * 730.5 / 1000
        march *= 1.12 ** (-14 / 365.25)
        assert [record[4] for record in records] == pytest.approx(
            [0.0, 0.0, march], rel=1e-12
        )
        [signalled] = _with_code(diagnostics, _SIGNALLED)
        assert signalled.severity is dx.Severity.INFO
        assert signalled.title == "GNL signalled cost exported (2)"
        assert signalled.table is not None
        assert signalled.table.columns == [
            "Stage",
            "Month",
            "Hours",
            "GNL plants",
            "Discount factor",
            "10³ R$",
        ]
        assert [row[:3] for row in signalled.table.rows] == [
            [0, "2026-02", 730.5],
            [2, "2026-03", 730.5],
        ]
        assert (
            signalled.table.rows[0][3]
            == "86 GNL_A: 100.5 MW x 0, 87 GNL_B: 102.5 MW x 0"
        )
        assert (
            signalled.table.rows[1][3]
            == "86 GNL_A: 100.5 MW x 1, 87 GNL_B: 102.5 MW x 1"
        )
        assert signalled.table.rows[1][5] == records[2][4]
        wording = json.dumps(signalled.to_dict())
        assert [token for token in _REPOSITORY_TOKENS if token in wording] == []

    def test_an_export_without_a_simulation_reports_no_signalled_cost(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, output_dir, _GnlScenario()
        )

        assert result == 0
        records = read_mapcut(output_dir / "mapcut.rv0").cost_records
        assert [record[4] for record in records] == [0.0, 0.0, 0.0]
        assert _with_code(diagnostics, _SIGNALLED) == []
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert _SIGNALLED_ZERO_NOTE in unwritten.notes

    def test_a_cortesh_without_the_second_month_is_refused(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        source = replace(
            gnl_source,
            patamar_fractions={
                key: shares
                for key, shares in PATAMAR_FRACTIONS.items()
                if key != (2026, 3)
            },
        )

        result, diagnostics = _export_gnl(
            gnl_case_dir, source, tmp_path / "dessem_fcf", _GnlScenario()
        )

        assert result != 0
        assert "second month after the study" in json.dumps(
            [d.to_dict() for d in diagnostics]
        )


class TestGnlCommittedCostDiagnostic:
    """The committed-cost diagnostic reads its value back from mapcut and keeps a fixed header."""

    _COLUMNS = ["Stage", "Period", "Hours", "GNL plants", "10³ R$"]

    @staticmethod
    def _export_two_plants(
        case_dir: Path, source: SourceDeck, output_dir: Path
    ) -> list[dx.Diagnostic]:
        write_commitments(
            case_dir,
            weekly_windows(100, (10.0, 0.0, 0.0)) + weekly_windows(102, (5.0, 20.0)),
        )
        result, diagnostics = _export_gnl(case_dir, source, output_dir, _GnlScenario())
        assert result == 0
        return _with_code(diagnostics, _COMMITTED)

    @staticmethod
    def _export_zero_mw(
        case_dir: Path, source: SourceDeck, output_dir: Path
    ) -> list[dx.Diagnostic]:
        result, diagnostics = _run_export_on_policy(
            case_dir, source, output_dir, _make_pools_dict(), _make_manifest()
        )
        assert result == 0
        return _with_code(diagnostics, _COMMITTED)

    def test_two_plant_table_lists_every_plant_in_every_stage(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        (committed,) = self._export_two_plants(gnl_case_dir, gnl_source, tmp_path)

        assert committed.severity == dx.Severity.INFO
        assert committed.category == "FCF export"
        assert committed.table is not None
        assert committed.table.columns == self._COLUMNS
        assert committed.table.rows == [
            [
                0,
                "2026-01-01 to 2026-01-08",
                168.0,
                "86 GNL_A: 10 MW, 87 GNL_B: 5 MW",
                588.0,
            ],
            [
                1,
                "2026-01-08 to 2026-01-15",
                168.0,
                "86 GNL_A: 0 MW, 87 GNL_B: 20 MW",
                1008.0,
            ],
            [2, "2026-01-15 to 2026-01-22", 168.0, "86 GNL_A: 0 MW, 87 GNL_B: -", 0.0],
        ]
        assert len(committed.notes) == 2

    def test_a_covered_stage_at_zero_mw_is_reported_as_zero_mw(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        (committed,) = self._export_zero_mw(
            synthetic_case_dir, synthetic_source, tmp_path
        )

        assert committed.table is not None
        assert committed.table.columns == self._COLUMNS
        assert [row[3:] for row in committed.table.rows] == [
            ["86 GNL_A: 0 MW", 0.0]
        ] * 3

    def test_header_is_fixed_with_two_plants(
        self, gnl_case_dir: Path, gnl_source: SourceDeck, tmp_path: Path
    ) -> None:
        (committed,) = self._export_two_plants(gnl_case_dir, gnl_source, tmp_path)

        assert committed.table is not None
        assert committed.table.to_dict()["columns"] == self._COLUMNS

    def test_header_is_fixed_with_one_plant(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        (committed,) = self._export_zero_mw(
            synthetic_case_dir, synthetic_source, tmp_path
        )

        assert committed.table is not None
        assert committed.table.to_dict()["columns"] == self._COLUMNS

    def test_a_case_without_gnl_thermals_emits_none(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _rewrite_gnl_lead(synthetic_case_dir, None)

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir,
            replace(synthetic_source, gnl_thermals=()),
            tmp_path,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert _with_code(diagnostics, _COMMITTED) == []


class TestCrossCheckIntegration:
    """Integration tests for cross-check and pair rejection."""

    @pytest.fixture
    def matched_pair(self, tmp_path: Path) -> tuple[Path, Path]:
        """Create a matched mapcut/cortdeco pair."""
        mapcut = tmp_path / "mapcut.rv0"
        cortdeco = tmp_path / "cortdeco.rv0"

        # Create minimal valid files
        # mapcut: at least RECORD_SIZE bytes
        mapcut.write_bytes(b"\x00" * 48020)
        # cortdeco: at least TAMANHO_CORTE bytes
        cortdeco.write_bytes(b"\x00" * 26976)

        return mapcut, cortdeco

    def test_reject_pair_renames_files(self, matched_pair: tuple[Path, Path]) -> None:
        """Test that reject_pair renames both files."""
        mapcut, cortdeco = matched_pair

        reject_pair(mapcut, cortdeco)

        assert not mapcut.exists()
        assert not cortdeco.exists()
        assert mapcut.with_suffix(".rv0.rejected").exists()
        assert cortdeco.with_suffix(".rv0.rejected").exists()

    def test_reject_pair_handles_missing_mapcut(self, tmp_path: Path) -> None:
        """Test reject_pair when mapcut doesn't exist."""
        mapcut = tmp_path / "mapcut.rv0"
        cortdeco = tmp_path / "cortdeco.rv0"
        cortdeco.write_bytes(b"\x00" * 100)

        # Should not raise
        reject_pair(mapcut, cortdeco)

        assert cortdeco.with_suffix(".rv0.rejected").exists()

    def test_reject_pair_handles_missing_cortdeco(self, tmp_path: Path) -> None:
        """Test reject_pair when cortdeco doesn't exist."""
        mapcut = tmp_path / "mapcut.rv0"
        cortdeco = tmp_path / "cortdeco.rv0"
        mapcut.write_bytes(b"\x00" * 100)

        # Should not raise
        reject_pair(mapcut, cortdeco)

        assert mapcut.with_suffix(".rv0.rejected").exists()

    def test_cross_check_refuses_later_node_gnl(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )
        mapcut_path = output_dir / "mapcut.rv0"
        cortdeco_path = output_dir / "cortdeco.rv0"
        scalars = read_mapcut(mapcut_path).scalars
        cross_check_pair(mapcut_path, cortdeco_path)

        pi_gnl = 4  # three hydros, no travel-time plants
        later_node_record = next(
            index
            for index in range(scalars.numero_cortes)
            if node_and_iteration(index, scalars.numero_semanas)[0] > 0
        )
        with cortdeco_path.open("r+b") as handle:
            handle.seek(later_node_record * TAMANHO_CORTE + 4 + 8 * pi_gnl)
            handle.write(np.array([1.0], dtype="<f8").tobytes())

        with pytest.raises(LayoutError, match="first cut-building node"):
            cross_check_pair(mapcut_path, cortdeco_path)


class TestFailureManifest:
    """Integration tests for failure manifest creation."""

    def test_failure_manifest_on_format_error(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        """Test that failure manifest is written on PolicyFormatError."""
        from novomodelo_bridge.dessem.exporters.fcf.core.reader import PolicyFormatError

        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as mock_read:
            mock_read.side_effect = PolicyFormatError("test error")

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
            )

            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        assert result == 1
        manifest_path = output_dir / "export_manifest.json"
        assert manifest_path.exists()

        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == "failed"
        assert "failed_step" in manifest

    def test_failure_manifest_on_mapping_error(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        """Test that failure manifest is written on MappingError."""
        from novomodelo_bridge.dessem.exporters.fcf.core.mapper import MappingError

        output_dir = tmp_path / "dessem_fcf"
        mock_manifest = _make_manifest()
        mock_pools = {
            i: _make_pool(i, i, i, _make_slots(3), n_pieces=5) for i in range(4)
        }

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.travel_time_plants"
            ) as mock_travel,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)
            mock_travel.side_effect = MappingError("plant 102 has no VI record")

            settings = ExportSettings(
                eco_subdirectory="eco",
                content_subdirectory="content",
                include_terminal_pool=False,
            )

            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=settings,
            )

        assert result == 1
        manifest_path = output_dir / "export_manifest.json"
        assert manifest_path.exists()

        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == "failed"

    def test_failure_manifest_on_input_read_error(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        """A missing initial_conditions.json is a handled export failure."""
        (synthetic_case_dir / "initial_conditions.json").unlink()
        output_dir = tmp_path / "dessem_fcf"

        with (
            dx.collect() as diagnostics,
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 1
        errors = [d for d in diagnostics if d.code == "dessem-fcf-export-failed"]
        assert len(errors) == 1
        assert "initial_conditions.json" in errors[0].summary
        assert errors[0].notes == ["Failed step: read settings-derived inputs"]

        manifest: dict[str, Any] = json.loads(
            (output_dir / "export_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "read settings-derived inputs"
        assert not (output_dir / "mapcut.rv0").exists()

    def test_a_policy_with_only_warm_start_cuts_fails_the_export(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        slots = _make_slots(3)
        pools = {
            i: _make_pool(i, i, i, slots, n_pieces=2, warm_start=2) for i in range(3)
        }

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir, synthetic_source, output_dir, pools, _make_manifest()
        )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert "trained no cuts" in failed.summary
        assert failed.notes == ["Failed step: select the trunk pools"]
        assert _with_code(diagnostics, "dessem-fcf-cut-pools-unexpected") == []
        manifest: dict[str, Any] = json.loads(
            (output_dir / "export_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["failed_step"] == "select the trunk pools"

    def test_an_output_path_that_is_a_file_fails_the_export(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        output_dir.write_text("not a directory", encoding="utf-8")

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        # OSError quotes the path with repr, which doubles Windows backslashes.
        assert repr(str(output_dir)) in failed.summary
        assert failed.notes == ["Failed step: create the output directory"]
        [unwritten] = _with_code(diagnostics, "dessem-fcf-failure-manifest-unwritten")
        assert unwritten.severity is dx.Severity.WARNING
        assert output_dir.read_text(encoding="utf-8") == "not a directory"

    def test_an_unreadable_storage_bounds_file_fails_the_export(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        bounds = synthetic_case_dir / "constraints" / "hydro_bounds.parquet"
        bounds.parent.mkdir(exist_ok=True)
        bounds.write_bytes(b"not a parquet file")

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            tmp_path / "dessem_fcf",
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert "hydro_bounds.parquet" in failed.summary
        assert failed.notes == ["Failed step: build mapping quantities"]


class TestExportFindings:
    """What the exported pair leaves out is reported, never only logged."""

    def test_every_export_lists_the_mapcut_fields_written_as_zeros(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            tmp_path / "dessem_fcf",
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        [zeros] = _with_code(diagnostics, "dessem-fcf-mapcut-fields-zero")
        assert zeros.severity is dx.Severity.WARNING
        assert zeros.title == "mapcut.rv0 fields written as zeros"
        assert zeros.table is not None
        assert zeros.table.rows[0] == ["records 4-17", "physical hydro data", "P1"]
        assert [row[2] for row in zeros.table.rows[1:]] == ["P11"] * 3
        assert {row[0] for row in zeros.table.rows[1:]} == {
            "reg 10, one record per stage"
        }
        assert _with_code(diagnostics, "dessem-fcf-cut-pools-unexpected") == []

    def test_the_zero_cost_parcels_are_reg_10s_other_fields(self) -> None:
        assert set(_ZERO_COST_PARCELS) == set(COST_FIELDS) - {
            "taxa_desconto",
            "geracao_termica_minima_sinalizada_gnl",
            "geracao_termica_minima_gerada_gnl",
        }

    def test_dropped_inflow_lag_coefficients_are_counted_per_pool(self) -> None:
        with dx.collect() as found:
            _emit_inflow_lag_drop_warning(
                InflowLagAudit(per_pool=((0, 4), (1, 0)), total=4)
            )
            _emit_inflow_lag_drop_warning(InflowLagAudit(per_pool=((0, 0),), total=0))

        [dropped] = found
        assert dropped.code == "dessem-fcf-inflow-lag-coefficients-dropped"
        assert dropped.title == "Inflow-lag coefficients dropped (4)"
        assert dropped.notes[0] == "Pool 0: 4 coefficients."

    def test_pools_without_cuts_are_reported(self) -> None:
        with dx.collect() as found:
            _emit_cut_pool_mismatch((0, 1), 3)
            _emit_cut_pool_mismatch((0, 1, 2), 3)

        [mismatch] = found
        assert mismatch.code == "dessem-fcf-cut-pools-unexpected"
        assert mismatch.notes == ["Pools holding cuts: 0, 1."]

    def test_a_pair_failing_its_check_is_reported_as_renamed(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.cross_check_pair",
            side_effect=LayoutError("read-back mismatch"),
        ):
            result, diagnostics = _run_export_on_policy(
                synthetic_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes[1:] == [
            f"{name} is kept as {name}.rejected, so DESSEM cannot read it by mistake."
            for name in ("mapcut.rv0", "cortdeco.rv0")
        ]
        assert (output_dir / "mapcut.rv0.rejected").exists()

    def test_an_unwritable_failure_manifest_is_reported(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        from novomodelo_bridge.dessem.exporters.fcf.core.reader import PolicyFormatError

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy",
                side_effect=PolicyFormatError("test error"),
            ),
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_export_manifest",
                side_effect=OSError("disk full"),
            ),
            dx.collect() as diagnostics,
        ):
            result = run_export(
                case_dir=synthetic_case_dir,
                source=synthetic_source,
                output_dir=tmp_path / "dessem_fcf",
                settings=ExportSettings(),
            )

        assert result == 1
        [unwritten] = _with_code(diagnostics, "dessem-fcf-failure-manifest-unwritten")
        assert unwritten.title == "export_manifest.json could not be written"
        assert unwritten.notes == ["Reason: OSError: disk full"]


def _write_initial_storage(case_dir: Path, storage_hm3: dict[int, float]) -> None:
    path = case_dir / "initial_conditions.json"
    conditions = json.loads(path.read_text(encoding="utf-8"))
    conditions["storage"] = [
        {"hydro_id": hydro_id, "value_hm3": value_hm3}
        for hydro_id, value_hm3 in storage_hm3.items()
    ]
    path.write_text(json.dumps(conditions), encoding="utf-8")


def _add_nw_hydro(
    case_dir: Path, *, entry_stage_id: int | None = 3, uhe_b_downstream: int = 101
) -> None:
    """Add hydro 104, UHE_NW, which drains into hydro 101 and holds 50 hm3."""
    path = case_dir / "system" / "hydros.json"
    hydros = json.loads(path.read_text(encoding="utf-8"))
    hydros["hydros"][1]["downstream_id"] = uhe_b_downstream
    hydros["hydros"].append(
        {
            "id": 104,
            "name": "UHE_NW",
            "downstream_id": 101,
            "entry_stage_id": entry_stage_id,
            "reservoir": {"min_storage_hm3": 0.0, "max_storage_hm3": 80.0},
        }
    )
    path.write_text(json.dumps(hydros), encoding="utf-8")
    _write_initial_storage(case_dir, {104: 50.0})


def _nw_source(
    source: SourceDeck, dormant_codes: tuple[int, ...] = (104,)
) -> SourceDeck:
    return replace(
        source,
        hydros={**source.hydros, 104: SourceHydro(code=104, name="UHE_NW")},
        names=replace(source.names, hydros={**source.names.hydros, 104: "UHE_NW"}),
        dormant_codes=dormant_codes,
    )


def _without_fourth_axis(pool: StageCutPool, frozen_storage_hm3: float) -> StageCutPool:
    return replace(
        pool,
        state_dimension=3,
        slots=pool.slots[:3],
        pieces=tuple(
            replace(
                piece,
                intercept=piece.intercept
                + float(piece.coefficients[3]) * frozen_storage_hm3,
                coefficients=piece.coefficients[:3].copy(),
            )
            for piece in pool.pieces
        ),
    )


def _export_pair(
    case_dir: Path,
    source: SourceDeck,
    pools: dict[int, StageCutPool],
    output_dir: Path,
) -> tuple[bytes, bytes]:
    result, _ = _run_export_on_policy(
        case_dir, source, output_dir, pools, _make_manifest()
    )
    assert result == 0
    return (output_dir / "mapcut.rv0").read_bytes(), (
        output_dir / "cortdeco.rv0"
    ).read_bytes()


class TestNeverActiveHydroExport:
    """Premise P16: a hydro that never enters the horizon leaves the pair, frozen."""

    def test_export_equals_the_export_of_the_case_without_the_hydro(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        wide_pools = {
            i: _make_pool(i, i, i, _make_slots(4), n_pieces=5) for i in range(3)
        }
        twin_pools = {i: _without_fourth_axis(p, 50.0) for i, p in wide_pools.items()}
        twin = _export_pair(
            synthetic_case_dir, synthetic_source, twin_pools, tmp_path / "twin"
        )

        _add_nw_hydro(synthetic_case_dir)
        wide = _export_pair(
            synthetic_case_dir,
            _nw_source(synthetic_source),
            wide_pools,
            tmp_path / "wide",
        )

        assert wide == twin

    def test_case_without_never_active_hydros_exports_unchanged(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _make_pools_dict()
        plain = _export_pair(
            synthetic_case_dir, synthetic_source, pools, tmp_path / "plain"
        )

        path = synthetic_case_dir / "system" / "hydros.json"
        hydros = json.loads(path.read_text(encoding="utf-8"))
        for entry, stage in zip(hydros["hydros"], (None, 1, 2), strict=True):
            entry["entry_stage_id"] = stage
        path.write_text(json.dumps(hydros), encoding="utf-8")
        _write_initial_storage(synthetic_case_dir, {101: 10.0, 102: 20.0, 103: 30.0})
        declared = _export_pair(
            synthetic_case_dir, synthetic_source, pools, tmp_path / "declared"
        )

        assert declared == plain

    @pytest.mark.parametrize(
        (
            "dormant_codes",
            "entry_stage_id",
            "uhe_b_downstream",
            "priced_bucket",
            "named",
        ),
        [
            pytest.param(
                (),
                3,
                101,
                False,
                "hydro 104 (UHE_NW, plant 104)",
                id="outside-the-nw-set",
            ),
            pytest.param(
                (104,), None, 101, False, "hydro 104 (UHE_NW, plant 104)", id="nw-kept"
            ),
            pytest.param(
                (104,), 3, 104, False, "hydro 102 (UHE_B, plant 102)", id="drained-into"
            ),
            pytest.param(
                (104,),
                3,
                101,
                True,
                "pool 0 prices a transit bucket of hydro 104",
                id="priced-transit-bucket",
            ),
        ],
    )
    def test_a_refused_shape_fails_the_export_before_any_file_is_written(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        dormant_codes: tuple[int, ...],
        entry_stage_id: int | None,
        uhe_b_downstream: int,
        priced_bucket: bool,
        named: str,
    ) -> None:
        _add_nw_hydro(
            synthetic_case_dir,
            entry_stage_id=entry_stage_id,
            uhe_b_downstream=uhe_b_downstream,
        )
        bucket = (_bucket(20260108, 20260115),) if priced_bucket else ()
        slots = _make_slots(4) + tuple(replace(b, entity_id=104) for b in bucket)
        pools = {i: _make_pool(i, i, i, slots, n_pieces=5) for i in range(3)}
        output_dir = tmp_path / "dessem_fcf"

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            dx.collect() as diagnostics,
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), pools)
            result = run_export(
                case_dir=synthetic_case_dir,
                source=_nw_source(synthetic_source, dormant_codes),
                output_dir=output_dir,
                settings=ExportSettings(emit_audit_csv=True),
            )

        assert result == 1
        assert {p.name for p in output_dir.iterdir()} == {"export_manifest.json"}
        [failed] = _with_code(list(diagnostics), "dessem-fcf-export-failed")
        assert named in failed.summary


def _set_min_storage(case_dir: Path, min_storage_hm3: dict[int, float]) -> None:
    path = case_dir / "system" / "hydros.json"
    hydros = json.loads(path.read_text(encoding="utf-8"))
    for entry in hydros["hydros"]:
        if entry["id"] in min_storage_hm3:
            entry["reservoir"]["min_storage_hm3"] = min_storage_hm3[entry["id"]]
    path.write_text(json.dumps(hydros), encoding="utf-8")


# UHE_A keeps a reservoir above 20 hm3; UHE_C runs of the river, its minimum
# equal to its 150 hm3 maximum.
_MIN_STORAGE_HM3 = {101: 20.0, 103: 150.0}


def _priced_pools() -> dict[int, StageCutPool]:
    """Storage of UHE_C, UHE_A and UHE_B in that slot order, GNL and in-transit water."""
    return _travel_time_pools(*_GNL_SLOTS[3:], storage_ids=(103, 101, 102))


def _written_node_and_piece(
    pools: dict[int, StageCutPool], cut: CortdecoCut
) -> tuple[int, AffinePieceRecord]:
    """The node and piece *cut* holds; premise P13's extra record repeats the last node's last."""
    n_nodes = len(pools)
    node, iteration = (
        (n_nodes - 1, len(pools[n_nodes - 1].pieces) - 1)
        if cut.is_extra_record
        else node_and_iteration(cut.record_index, n_nodes)
    )
    return node, pools[node].pieces[iteration]


def _written_piece(
    pools: dict[int, StageCutPool], cut: CortdecoCut
) -> AffinePieceRecord:
    return _written_node_and_piece(pools, cut)[1]


def _useful_rhs(piece: AffinePieceRecord, hm3_by_position: dict[int, float]) -> float:
    """The RHS the export writes, in 10^3 R$, for storage slot positions at those hm3."""
    folded = sum(
        float(piece.coefficients[position]) * hm3
        for position, hm3 in hm3_by_position.items()
    )
    return (piece.intercept + folded) / 1000


def _export_cortdeco(
    case_dir: Path,
    source: SourceDeck,
    pools: dict[int, StageCutPool],
    output_dir: Path,
    *,
    emit_audit_csv: bool = False,
) -> CortdecoContents:
    result, _ = _run_export_on_policy(
        case_dir,
        source,
        output_dir,
        pools,
        _make_manifest(),
        emit_audit_csv=emit_audit_csv,
    )
    assert result == 0
    _, cortdeco = cross_check_pair(
        output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
    )
    return cortdeco


def _csv_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


class TestUsefulVolumeRhs:
    """Premise P17: each cut's RHS is in useful volume, above each plant's minimum."""

    @pytest.fixture
    def case_dir(self, gnl_case_dir: Path, travel_time_case_dir: Path) -> Path:
        assert gnl_case_dir == travel_time_case_dir
        return gnl_case_dir

    @pytest.fixture
    def source(self, gnl_source: SourceDeck) -> SourceDeck:
        return replace(gnl_source, travel_time_codes=(102,))

    def test_every_record_adds_each_written_plants_coefficient_times_its_minimum(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        _set_min_storage(case_dir, _MIN_STORAGE_HM3)

        cortdeco = _export_cortdeco(case_dir, source, pools, tmp_path / "useful")

        assert cortdeco.cuts[-1].is_extra_record
        for cut in cortdeco.cuts:
            piece = _written_piece(pools, cut)
            assert cut.rhs == _useful_rhs(piece, {0: 150.0, 1: 20.0})

    def test_a_wide_range_plant_locked_at_every_stage_takes_the_locked_storage(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        _set_min_storage(case_dir, {101: 20.0, 103: 50.0})
        stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
        write_storage_bounds(
            case_dir,
            [(103, stage["id"], None, 150.0, 150.0) for stage in stages["stages"]],
        )

        cortdeco = _export_cortdeco(case_dir, source, pools, tmp_path / "locked")

        for cut in cortdeco.cuts:
            piece = _written_piece(pools, cut)
            assert cut.rhs == _useful_rhs(piece, {0: 150.0, 1: 20.0})

    def test_a_run_of_river_plant_locked_on_some_stages_keeps_its_entity_minimum(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        _set_min_storage(case_dir, {101: 20.0, 103: 50.0})
        write_storage_bounds(
            case_dir, [(103, stage, None, 150.0, 150.0) for stage in (0, 2)]
        )

        cortdeco = _export_cortdeco(case_dir, source, pools, tmp_path / "partly")

        written_stages = set()
        for cut in cortdeco.cuts:
            stage, piece = _written_node_and_piece(pools, cut)
            written_stages.add(stage)
            assert cut.rhs == _useful_rhs(piece, {0: 50.0, 1: 20.0})
        assert written_stages == {0, 1, 2}

    def test_only_the_rhs_moves_from_the_total_volume_export(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        total = _export_cortdeco(case_dir, source, pools, tmp_path / "total")
        _set_min_storage(case_dir, _MIN_STORAGE_HM3)
        useful = _export_cortdeco(case_dir, source, pools, tmp_path / "useful")

        assert any(cut.pi_qdefp.any() for cut in total.cuts)
        assert any(cut.pi_gnl.any() for cut in total.cuts)
        for before, after in zip(total.cuts, useful.cuts, strict=True):
            assert after.rhs != before.rhs
            assert after.next_index == before.next_index
            assert after.pi_varm.tolist() == before.pi_varm.tolist()
            assert after.pi_qdefp.tolist() == before.pi_qdefp.tolist()
            assert after.pi_gnl.tolist() == before.pi_gnl.tolist()
        assert (tmp_path / "useful" / "mapcut.rv0").read_bytes() == (
            tmp_path / "total" / "mapcut.rv0"
        ).read_bytes()

    def test_a_never_active_hydro_folds_its_initial_storage_not_its_minimum(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _add_nw_hydro(synthetic_case_dir)
        _set_min_storage(synthetic_case_dir, {**_MIN_STORAGE_HM3, 104: 5.0})
        pools = {i: _make_pool(i, i, i, _make_slots(4), n_pieces=5) for i in range(3)}

        cortdeco = _export_cortdeco(
            synthetic_case_dir, _nw_source(synthetic_source), pools, tmp_path / "out"
        )

        for cut in cortdeco.cuts:
            piece = _written_piece(pools, cut)
            assert cut.pi_varm.tolist() == (piece.coefficients[:3] / 1000).tolist()
            assert cut.rhs == _useful_rhs(piece, {0: 20.0, 2: 150.0, 3: 50.0})

    def test_eco_csvs_keep_the_raw_intercept_and_content_csvs_the_written_rhs(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        _set_min_storage(case_dir, _MIN_STORAGE_HM3)
        output_dir = tmp_path / "dessem_fcf"

        cortdeco = _export_cortdeco(
            case_dir, source, pools, output_dir, emit_audit_csv=True
        )

        for pool_id, pool in pools.items():
            eco = _csv_rows(eco_csv_path(output_dir, "eco", pool_id))
            assert [float(row["intercept"]) for row in eco] == [
                piece.intercept for piece in pool.pieces
            ]
        content = _csv_rows(output_dir / "content" / "cortdeco_content.csv")
        for row, cut in zip(content, cortdeco.cuts, strict=True):
            piece = _written_piece(pools, cut)
            assert float(row["rhs"]) == _useful_rhs(piece, {0: 150.0, 1: 20.0})


# UHE_A's dated minimum volume drops from the third stage, as an AC VOLMIN
# record does; UHE_B's drops too. UHE_C, run of the river, has no series.
_STAGE_MIN_STORAGE_HM3 = {101: (100.0, 100.0, 40.0), 102: (6.0, 6.0, 5.0)}
_ENVELOPE_MIN_STORAGE_HM3 = {101: 40.0, 102: 5.0, 103: 150.0}


class TestStageMinimumRhs:
    """Premise P17: a reservoir's useful volume starts at the minimum in force at its pool's stage."""

    @pytest.fixture
    def case_dir(self, gnl_case_dir: Path, travel_time_case_dir: Path) -> Path:
        assert gnl_case_dir == travel_time_case_dir
        _set_min_storage(gnl_case_dir, _ENVELOPE_MIN_STORAGE_HM3)
        return gnl_case_dir

    @pytest.fixture
    def source(self, gnl_source: SourceDeck) -> SourceDeck:
        return replace(
            gnl_source,
            travel_time_codes=(102,),
            reservoir_min_storage_hm3=_STAGE_MIN_STORAGE_HM3,
        )

    def test_each_cut_takes_the_minimum_in_force_at_its_pools_stage(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()

        cortdeco = _export_cortdeco(case_dir, source, pools, tmp_path / "staged")

        assert cortdeco.cuts[-1].is_extra_record
        for cut in cortdeco.cuts:
            stage, piece = _written_node_and_piece(pools, cut)
            assert cut.rhs == _useful_rhs(
                piece,
                {
                    0: 150.0,
                    1: _STAGE_MIN_STORAGE_HM3[101][stage],
                    2: _STAGE_MIN_STORAGE_HM3[102][stage],
                },
            )

    def test_a_run_of_river_plant_keeps_its_minimum_in_hydros_json(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        pools = _priced_pools()
        _set_min_storage(case_dir, {103: 120.0})

        cortdeco = _export_cortdeco(case_dir, source, pools, tmp_path / "out")

        for cut in cortdeco.cuts:
            stage, piece = _written_node_and_piece(pools, cut)
            assert cut.rhs == _useful_rhs(
                piece,
                {
                    0: 120.0,
                    1: _STAGE_MIN_STORAGE_HM3[101][stage],
                    2: _STAGE_MIN_STORAGE_HM3[102][stage],
                },
            )

    def test_a_deck_with_another_number_of_stages_fails_the_export(
        self, case_dir: Path, source: SourceDeck, tmp_path: Path
    ) -> None:
        shorter = replace(source, reservoir_min_storage_hm3={101: (100.0, 40.0)})

        result, diagnostics = _run_export_on_policy(
            case_dir, shorter, tmp_path / "out", _priced_pools(), _make_manifest()
        )

        assert result == 1
        [failed] = _with_code(list(diagnostics), "dessem-fcf-export-failed")
        assert "2 stages" in failed.summary
        assert "3 stages" in failed.summary
        assert "the deck the case was converted from" in failed.summary

    @pytest.mark.parametrize("stage", [-1, 3])
    def test_a_pool_outside_the_cases_stages_fails_the_export(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        stage: int,
    ) -> None:
        pools = {
            i: _make_pool(i, i, stage if i == 2 else i, _make_slots(3), n_pieces=5)
            for i in range(3)
        }
        source = replace(synthetic_source, reservoir_min_storage_hm3={101: (1.0,) * 3})

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir, source, tmp_path / "out", pools, _make_manifest()
        )

        assert result == 1
        [failed] = _with_code(list(diagnostics), "dessem-fcf-export-failed")
        assert f"stage {stage}" in failed.summary


def _price_every_bus_at(case_dir: Path, spot_price: float) -> None:
    buses = case_dir / "output" / "simulation" / "buses"
    for path in buses.glob("scenario_id=*/data.parquet"):
        table = pq.read_table(path)
        column = table.schema.get_field_index("spot_price")
        prices = pa.array([spot_price] * table.num_rows)
        pq.write_table(table.set_column(column, "spot_price", prices), path)


class TestInfofcfPlanning:
    """The infofcf.dat is assembled before anything is written."""

    def test_phases_are_reported_in_label_order(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        phases: list[str] = []

        result, _ = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            tmp_path / "dessem_fcf",
            _make_pools_dict(),
            _make_manifest(),
            emit_audit_csv=True,
            on_phase=phases.append,
        )

        assert result == 0
        assert phases == list(EXPORT_PHASE_LABELS)
        assert len(EXPORT_PHASE_LABELS) == 16
        assert ExportPhase.READING_SIMULATION == "Reading simulation results"
        assert ExportPhase.WRITING_INFOFCF == "Writing infofcf.dat"
        assert ExportPhase.WRITING_PTOPER == "Writing ptoper.dat"

    def test_too_wide_value_refuses_the_export_before_any_write(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _price_every_bus_at(simulated_case_dir, 1e8)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes == ["Failed step: assemble infofcf.dat"]
        assert "BENFUT" in failed.summary
        assert not (output_dir / "mapcut.rv0").exists()
        assert not (output_dir / "cortdeco.rv0").exists()


_INFOFCF_UNWRITTEN = "dessem-fcf-infofcf-unwritten"
_SIGNALLED_ZERO_NOTE = (
    "Reg 10 of mapcut holds 0.0 for the signalled GNL generation in every "
    "stage, since the simulation's GNL decisions price it."
)


def _corrupt_bus_partition(case_dir: Path) -> None:
    write_corrupt_sim_parquet(case_dir / "output", "buses")


def _drop_first_bus_row(case_dir: Path) -> dict[str, Any]:
    path = case_dir / "output" / "simulation" / "buses" / "scenario_id=0001"
    path = path / "data.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(1), path)
    return table.slice(0, 1).to_pylist()[0]


def _earlier_infofcf(output_dir: Path) -> Path:
    output_dir.mkdir()
    earlier = output_dir / "infofcf.dat"
    earlier.write_bytes(b"earlier")
    return earlier


class TestInfofcfUnwritten:
    """An export without a usable simulation writes the pair and no infofcf.dat."""

    @pytest.mark.parametrize(
        ("case_fixture", "damage", "problem"),
        [
            pytest.param(
                "synthetic_case_dir",
                None,
                "the case has no output/simulation directory",
                id="absent",
            ),
            pytest.param(
                "simulated_case_dir",
                _corrupt_bus_partition,
                "output/simulation could not be read",
                id="unreadable",
            ),
        ],
    )
    def test_missing_simulation_writes_the_pair_only(
        self,
        request: pytest.FixtureRequest,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        case_fixture: str,
        damage: Callable[[Path], None] | None,
        problem: str,
    ) -> None:
        case_dir: Path = request.getfixturevalue(case_fixture)
        if damage is not None:
            damage(case_dir)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            case_dir, synthetic_source, output_dir, _make_pools_dict(), _make_manifest()
        )

        assert result == 0
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert not (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.severity is dx.Severity.WARNING
        assert unwritten.category == "FCF export"
        assert unwritten.title == "infofcf.dat and ptoper.dat not written"
        assert (
            "mapcut.rv0 and cortdeco.rv0 without infofcf.dat and ptoper.dat"
            in unwritten.summary
        )
        assert "FCFFIX GTERF, BENFUT or PTOPER" in unwritten.summary
        [note, signalled_note] = unwritten.notes
        assert note.startswith(problem)
        assert signalled_note == _SIGNALLED_ZERO_NOTE
        assert [
            record[4] for record in read_mapcut(output_dir / "mapcut.rv0").cost_records
        ] == [0.0] * 3
        assert unwritten.table is None
        assert unwritten.remediation is None
        wording = json.dumps(unwritten.to_dict())
        assert [token for token in _REPOSITORY_TOKENS if token in wording] == []
        assert "report" not in f"{unwritten.title} {unwritten.summary}"
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "ok"
        assert "infofcf" not in manifest["outputs"]
        assert "ptoper" not in manifest["outputs"]

    def test_incomplete_simulation_writes_the_pair_only(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        removed = _drop_first_bus_row(simulated_case_dir)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert not (output_dir / "infofcf.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.title == "infofcf.dat and ptoper.dat not written (1)"
        assert unwritten.notes == [_SIGNALLED_ZERO_NOTE]
        assert unwritten.table is not None
        assert unwritten.table.columns == [
            "File",
            "Entity ID",
            "Stage",
            "Block",
            "Scenarios without a value",
        ]
        assert unwritten.table.rows == [
            [
                "output/simulation/buses",
                removed["bus_id"],
                removed["stage_id"],
                removed["block_id"],
                "1",
            ]
        ]
        assert unwritten.table.caption == "Stage and block ids are 0-based."

    def test_force_deletes_an_earlier_infofcf_before_the_pair(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_infofcf(output_dir)
        seen: list[bool] = []

        def spy(header: MapcutHeader, path: Path) -> int:
            seen.append(earlier.exists())
            return write_mapcut(header, path)

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_mapcut",
            side_effect=spy,
        ):
            result, diagnostics = _run_export_on_policy(
                synthetic_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 0
        assert seen == [False]
        assert not earlier.exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.notes[-1] == (
            "An earlier infofcf.dat in the output directory was deleted so that "
            "it is not read with the new pair."
        )

    def test_rejected_pair_leaves_no_infofcf(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_infofcf(output_dir)

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.cross_check_pair",
            side_effect=LayoutError("read-back mismatch"),
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert (output_dir / "mapcut.rv0.rejected").exists()
        assert (output_dir / "cortdeco.rv0.rejected").exists()
        assert not earlier.exists()
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes[-1] == (
            "An earlier infofcf.dat in the output directory was deleted so that "
            "it is not read with the new pair."
        )

    def test_failed_deletion_keeps_the_earlier_pair(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_infofcf(output_dir)
        (output_dir / "mapcut.rv0").write_bytes(b"earlier mapcut")
        unlink = Path.unlink

        def refuse_earlier(path: Path, missing_ok: bool = False) -> None:
            if path == earlier:
                raise PermissionError("denied")
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", refuse_earlier)

        result, diagnostics = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 1
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes == ["Failed step: write mapcut"]
        assert (output_dir / "mapcut.rv0").read_bytes() == b"earlier mapcut"
        assert not (output_dir / "mapcut.rv0.rejected").exists()
        assert earlier.exists()


_MAPCUT_ZEROS = "dessem-fcf-mapcut-fields-zero"
_GNL_VARIES = "dessem-fcf-gnl-generation-varies"


def _generate_gnl_at(case_dir: Path, megawatts: dict[int, float]) -> None:
    """Set every GNL generation of each scenario to its value in *megawatts*."""
    thermals = case_dir / "output" / "simulation" / "thermals"
    for scenario, value in megawatts.items():
        path = thermals / f"scenario_id={scenario:04d}" / "data.parquet"
        table = pq.read_table(path)
        column = table.schema.get_field_index("generation_mw")
        generation = pa.array([value] * table.num_rows)
        pq.write_table(table.set_column(column, "generation_mw", generation), path)


def _read_back_with_changed_benfut(data: bytes) -> InfofcfContent:
    content = read_infofcf(data)
    first, *others = content.benfut
    return replace(content, benfut=(first._replace(cmo=first.cmo + 1.0), *others))


def _read_back_unparseable(data: bytes) -> InfofcfContent:
    raise LayoutError("a record that does not read")


def _exported_manifest(output_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(
        (output_dir / "export_manifest.json").read_text(encoding="utf-8")
    )
    return manifest


class TestInfofcfWritten:
    """infofcf.dat is written after the pair is validated and its diagnostics are out."""

    def test_complete_simulation_writes_infofcf(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        content = read_infofcf((output_dir / "infofcf.dat").read_bytes())
        assert content.sisgnl == (Sisgnl(1, 3, 3),)
        assert (
            tuple(record.hours for record in content.durpat) == _FEBRUARY_DURPAT_HOURS
        )
        assert [record.mw for record in content.gterf] == [0.0, 0.0, 0.0]
        assert len(content.benfut) == 15
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "ok"
        assert manifest["outputs"]["infofcf"] == str(output_dir / "infofcf.dat")
        assert _with_code(diagnostics, _INFOFCF_UNWRITTEN) == []

    def test_a_case_numbered_by_position_carries_the_sb_codes_of_its_buses(
        self,
        synthetic_case_dir: Path,
        synthetic_inputs: CaseInputs,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        position = {1: 0, 2: 1, 3: 2, 4: 3, 11: 4, 6: 5}
        system_dir = synthetic_case_dir / "system"
        buses = json.loads((system_dir / "buses.json").read_text(encoding="utf-8"))
        for bus in buses["buses"]:
            bus["id"] = position[bus["id"]]
        (system_dir / "buses.json").write_text(json.dumps(buses), encoding="utf-8")
        thermals_path = system_dir / "thermals.json"
        thermals = json.loads(thermals_path.read_text(encoding="utf-8"))
        for thermal in thermals["thermals"]:
            thermal["bus_id"] = position[thermal["bus_id"]]
        thermals_path.write_text(json.dumps(thermals), encoding="utf-8")
        write_infofcf_simulation(
            synthetic_case_dir,
            scenarios=(0,),
            stage_blocks={
                s.id: [(b.id, b.hours) for b in s.blocks]
                for s in synthetic_inputs.stages
            },
            bus_ids=sorted(position.values()),
            gnl_thermal_ids=[100],
            spot_price=lambda _scenario, _stage, _block, bus: 100.0 + bus,
            generation=lambda _scenario, _stage, _block, _thermal: 50.0,
            probabilities=(1.0,),
        )
        output_dir = tmp_path / "dessem_fcf"

        result, _ = _run_export_on_policy(
            synthetic_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        content = read_infofcf((output_dir / "infofcf.dat").read_bytes())
        assert content.sisgnl == (Sisgnl(1, 3, 3),)
        assert {(b.submarket, b.cmo) for b in content.benfut if b.stage == 1} == {
            (1, 100.0),
            (2, 101.0),
            (3, 102.0),
            (4, 103.0),
            (11, 104.0),
        }

    def test_pair_is_identical_with_and_without_simulation(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        with_simulation = tmp_path / "with_simulation"
        without_simulation = tmp_path / "without_simulation"

        result, _ = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            with_simulation,
            _make_pools_dict(),
            _make_manifest(),
        )
        assert result == 0
        shutil.rmtree(simulated_case_dir / "output" / "simulation")
        result, _ = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            without_simulation,
            _make_pools_dict(),
            _make_manifest(),
        )
        assert result == 0

        assert (with_simulation / "infofcf.dat").exists()
        assert (with_simulation / "ptoper.dat").exists()
        assert not (without_simulation / "infofcf.dat").exists()
        assert not (without_simulation / "ptoper.dat").exists()
        for name in ("mapcut.rv0", "cortdeco.rv0"):
            assert (with_simulation / name).read_bytes() == (
                without_simulation / name
            ).read_bytes()

    @pytest.mark.parametrize(
        "read_back",
        [
            pytest.param(_read_back_with_changed_benfut, id="changed_value"),
            pytest.param(_read_back_unparseable, id="unparseable"),
        ],
    )
    def test_read_back_mismatch_keeps_the_pair(
        self,
        simulated_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        read_back: Callable[[bytes], InfofcfContent],
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer.read_infofcf",
            side_effect=read_back,
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert (output_dir / "infofcf.dat.rejected").exists()
        assert not (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        assert sorted(p.name for p in output_dir.glob("*.rejected")) == [
            "infofcf.dat.rejected"
        ]
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "write infofcf.dat"
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.severity is dx.Severity.ERROR
        assert failed.notes == [
            "Failed step: write infofcf.dat",
            "infofcf.dat is kept as infofcf.dat.rejected, so DESSEM cannot read "
            "it by mistake.",
        ]
        assert len(_with_code(diagnostics, _MAPCUT_ZEROS)) == 1

    def test_disk_error_keeps_the_pair(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_infofcf",
            side_effect=OSError("no space left on device"),
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert list(output_dir.glob("infofcf.dat*")) == []
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "write infofcf.dat"
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes == ["Failed step: write infofcf.dat"]
        assert "infofcf.dat.rejected" not in json.dumps(failed.to_dict())
        assert len(_with_code(diagnostics, _MAPCUT_ZEROS)) == 1

    def test_gterf_carries_the_decision_for_the_delivery_the_cuts_price(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        synthetic_inputs: CaseInputs,
        tmp_path: Path,
    ) -> None:
        _simulate_gnl_case(
            gnl_case_dir, synthetic_inputs, lambda _scenario, thermal: thermal + 0.5
        )
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, output_dir, _GnlScenario()
        )

        assert result == 0
        content = read_infofcf((output_dir / "infofcf.dat").read_bytes())
        assert [(g.plant_code, g.block, g.mw) for g in content.gterf] == [
            (code, block, mw)
            for code, mw in ((86, 100.5), (87, 102.5))
            for block in (1, 2, 3)
        ]
        mapcut, _ = cross_check_pair(
            output_dir / "mapcut.rv0", output_dir / "cortdeco.rv0"
        )
        assert mapcut.gnl_trailing_block[::2] == FEBRUARY_BLOCK_HOURS
        assert tuple(d.hours for d in content.durpat) == (
            _FEBRUARY_DURPAT_HOURS * len(content.sisgnl)
        )
        assert _with_code(diagnostics, _GNL_VARIES) == []

    def test_a_missing_lane_leaves_infofcf_unwritten(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        synthetic_inputs: CaseInputs,
        tmp_path: Path,
    ) -> None:
        _simulate_gnl_case(
            gnl_case_dir, synthetic_inputs, lambda *_: 350.0, lanes_of=(100,)
        )
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, output_dir, _GnlScenario()
        )

        assert result == 0
        assert not (output_dir / "infofcf.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.table is not None
        assert unwritten.table.rows == [
            ["output/simulation/anticipated_lanes", 102, 0, "-", "0, 1"]
        ]

    def test_varying_decision_warns_with_min_and_max(
        self,
        gnl_case_dir: Path,
        gnl_source: SourceDeck,
        synthetic_inputs: CaseInputs,
        tmp_path: Path,
    ) -> None:
        _simulate_gnl_case(
            gnl_case_dir,
            synthetic_inputs,
            lambda scenario, thermal: 10.0 + 10.0 * scenario if thermal == 100 else 5.0,
        )

        result, diagnostics = _export_gnl(
            gnl_case_dir, gnl_source, tmp_path / "varying", _GnlScenario()
        )

        assert result == 0
        [varies] = _with_code(diagnostics, _GNL_VARIES)
        assert varies.severity is dx.Severity.WARNING
        assert varies.category == "FCF export"
        assert varies.title == "GNL generation varies across scenarios (1)"
        assert varies.remediation is None
        assert varies.table is not None
        assert varies.table.columns == [
            "Code",
            "Name",
            "Delivery",
            "Mean (MW)",
            "Min (MW)",
            "Max (MW)",
        ]
        assert varies.table.rows == [
            [86, "GNL_A", "2026-03-05 to 2026-03-12", "15.00", "10.00", "20.00"]
        ]
        wording = json.dumps(varies.to_dict())
        assert [token for token in _REPOSITORY_TOKENS if token in wording] == []

    def test_generation_varying_after_the_first_stage_does_not_warn(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _generate_gnl_at(simulated_case_dir, {0: 10.0, 1: 20.0})

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            tmp_path / "varying",
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert _with_code(diagnostics, _GNL_VARIES) == []


#: The delivery `_GNL_SLOTS` prices for both GNL plants of `gnl_case_dir`.
_GNL_DELIVERY = (date(2026, 3, 5), date(2026, 3, 12))


def _simulate_gnl_case(
    case_dir: Path,
    inputs: CaseInputs,
    decision: Callable[[int, int], float],
    lanes_of: Sequence[int] = (100, 102),
) -> None:
    """Give `gnl_case_dir` a simulation of two equiprobable scenarios whose
    first stage decides *decision* MW for each plant of *lanes_of*."""
    write_infofcf_simulation(
        case_dir,
        scenarios=(0, 1),
        stage_blocks={s.id: [(b.id, b.hours) for b in s.blocks] for s in inputs.stages},
        bus_ids=[bus.id for bus in inputs.buses],
        gnl_thermal_ids=[100, 102],
        spot_price=lambda *_: 100.0,
        generation=lambda *_: 50.0,
        probabilities=(0.5, 0.5),
        lanes=[(thermal, *_GNL_DELIVERY) for thermal in lanes_of],
        decision=decision,
    )


_PTOPER_VARIES = "dessem-fcf-ptoper-generation-varies"
_PTOPER_REMOVED = "dessem-fcf-ptoper-removed"
_STALE_PTOPER_NOTE = (
    "An earlier ptoper.dat in the output directory was deleted so that it is "
    "not read with the new pair."
)
# The synthetic stage 0 starts on 2026-01-01 with blocks of 24, 72 and 72 h that
# generate 50, 55 and 60 MW: (50 * 24 + 55 * 72 + 60 * 72) / 168.
_STAGE_ZERO_MEAN_MW = 56.43


def _earlier_ptoper(output_dir: Path) -> Path:
    output_dir.mkdir()
    earlier = output_dir / "ptoper.dat"
    earlier.write_bytes(b"earlier")
    return earlier


def _read_back_with_other_value(data: bytes) -> tuple[Ptoper, ...]:
    return (Ptoper(86, 1, 0.0),)


def _read_back_unparseable_ptoper(data: bytes) -> tuple[Ptoper, ...]:
    raise LayoutError("a record that does not read")


def _drop_stage_zero_gnl_rows(case_dir: Path) -> None:
    path = case_dir / "output" / "simulation" / "thermals" / "scenario_id=0001"
    path = path / "data.parquet"
    table = pq.read_table(path)
    keep = [stage != 0 for stage in table["stage_id"].to_pylist()]
    pq.write_table(table.filter(pa.array(keep)), path)


class TestPtoperWritten:
    """ptoper.dat is written beside infofcf.dat, or not at all."""

    def test_complete_simulation_writes_ptoper(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        data = (output_dir / "ptoper.dat").read_bytes()
        assert read_ptoper(data) == (Ptoper(86, 1, _STAGE_ZERO_MEAN_MW),)
        assert data.endswith(b"F" + b" " * 12 + b"56.43")
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "ok"
        assert manifest["outputs"]["ptoper"] == str(output_dir / "ptoper.dat")
        assert (output_dir / "infofcf.dat").exists()
        assert _with_code(diagnostics, _INFOFCF_UNWRITTEN) == []
        assert list(output_dir.glob("ptoper.dat.*")) == []

    def test_the_protected_outputs_are_the_files_an_export_writes_beside_its_csvs(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        result, _ = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
            emit_audit_csv=True,
        )

        assert result == 0
        protected = protected_output_paths(output_dir, synthetic_source.revision)
        assert [path.name for path in protected] == [
            f"mapcut.{synthetic_source.revision}",
            f"cortdeco.{synthetic_source.revision}",
            "infofcf.dat",
            "ptoper.dat",
            "export_manifest.json",
        ]
        assert {path for path in output_dir.iterdir() if path.is_file()} == set(
            protected
        )

    def test_blocks_that_generate_differently_warn_with_min_and_max(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            tmp_path / "dessem_fcf",
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        [varies] = _with_code(diagnostics, _PTOPER_VARIES)
        assert varies.severity is dx.Severity.WARNING
        assert varies.category == "FCF export"
        assert varies.title == "GNL generation varies over the first study stage (1)"
        assert "DESSEM sees one value" in varies.summary
        assert varies.remediation is None
        assert varies.table is not None
        assert varies.table.columns == [
            "Code",
            "Name",
            "Mean (MW)",
            "Min (MW)",
            "Max (MW)",
        ]
        assert varies.table.rows == [[86, "GNL_A", "56.43", "50.00", "60.00"]]
        assert varies.table.caption is None
        wording = json.dumps(varies.to_dict())
        assert [token for token in _REPOSITORY_TOKENS if token in wording] == []

    def test_equal_generation_writes_ptoper_without_a_warning(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _generate_gnl_at(simulated_case_dir, {0: 10.0, 1: 10.0})
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert _with_code(diagnostics, _PTOPER_VARIES) == []
        data = (output_dir / "ptoper.dat").read_bytes()
        assert read_ptoper(data) == (Ptoper(86, 1, 10.0),)
        assert data.endswith(b"F" + b" " * 14 + b"10.")

    def test_unusable_simulation_leaves_both_files_unwritten(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _corrupt_bus_partition(simulated_case_dir)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert not (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.title == "infofcf.dat and ptoper.dat not written"
        assert _with_code(diagnostics, _PTOPER_VARIES) == []
        assert "ptoper" not in _exported_manifest(output_dir)["outputs"]

    def test_gnl_rows_missing_at_the_first_stage_leave_both_files_unwritten(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _drop_stage_zero_gnl_rows(simulated_case_dir)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert not (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.table is not None
        assert unwritten.table.rows == [
            ["output/simulation/thermals", 100, 0, block, "1"] for block in range(3)
        ]

    def test_negative_first_stage_mean_leaves_both_files_unwritten(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _generate_gnl_at(simulated_case_dir, {0: -5.0, 1: -5.0})
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            synthetic_source,
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert not (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert (
            "GNL plant 86 (GNL_A) has a negative mean generation of -5.00 MW in "
            "the first study stage"
        ) in unwritten.notes

    def test_force_deletes_an_earlier_ptoper_before_the_pair(
        self, synthetic_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_ptoper(output_dir)
        seen: list[bool] = []

        def spy(header: MapcutHeader, path: Path) -> int:
            seen.append(earlier.exists())
            return write_mapcut(header, path)

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_mapcut",
            side_effect=spy,
        ):
            result, diagnostics = _run_export_on_policy(
                synthetic_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 0
        assert seen == [False]
        assert not earlier.exists()
        [unwritten] = _with_code(diagnostics, _INFOFCF_UNWRITTEN)
        assert unwritten.notes[-1] == _STALE_PTOPER_NOTE

    def test_rejected_pair_leaves_no_ptoper(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_ptoper(output_dir)

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.cross_check_pair",
            side_effect=LayoutError("read-back mismatch"),
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert not earlier.exists()
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes[-1] == _STALE_PTOPER_NOTE

    @pytest.mark.parametrize(
        "read_back",
        [
            pytest.param(_read_back_with_other_value, id="changed_value"),
            pytest.param(_read_back_unparseable_ptoper, id="unparseable"),
        ],
    )
    def test_failed_ptoper_read_back_keeps_the_pair_and_infofcf(
        self,
        simulated_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        read_back: Callable[[bytes], tuple[Ptoper, ...]],
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer.read_ptoper",
            side_effect=read_back,
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert (output_dir / "infofcf.dat").exists()
        assert (output_dir / "ptoper.dat.rejected").exists()
        assert not (output_dir / "ptoper.dat").exists()
        assert sorted(p.name for p in output_dir.glob("*.rejected")) == [
            "ptoper.dat.rejected"
        ]
        manifest = _exported_manifest(output_dir)
        assert manifest["status"] == "failed"
        assert manifest["failed_step"] == "write ptoper.dat"
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.severity is dx.Severity.ERROR
        assert failed.notes == [
            "Failed step: write ptoper.dat",
            "ptoper.dat is kept as ptoper.dat.rejected, so DESSEM cannot read "
            "it by mistake.",
        ]
        assert _with_code(diagnostics, _PTOPER_VARIES) == []

    def test_ptoper_oserror_leaves_no_ptoper_file(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        output_dir = tmp_path / "dessem_fcf"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_ptoper",
            side_effect=OSError("no space left on device"),
        ):
            result, diagnostics = _run_export_on_policy(
                simulated_case_dir,
                synthetic_source,
                output_dir,
                _make_pools_dict(),
                _make_manifest(),
            )

        assert result == 1
        assert (output_dir / "infofcf.dat").exists()
        assert list(output_dir.glob("ptoper.dat*")) == []
        manifest = _exported_manifest(output_dir)
        assert manifest["failed_step"] == "write ptoper.dat"
        [failed] = _with_code(diagnostics, "dessem-fcf-export-failed")
        assert failed.notes == ["Failed step: write ptoper.dat"]
        assert "ptoper.dat.rejected" not in json.dumps(failed.to_dict())

    def test_case_without_gnl_plants_writes_infofcf_and_no_ptoper(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _rewrite_gnl_lead(simulated_case_dir, None)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            replace(synthetic_source, gnl_thermals=()),
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert (output_dir / "infofcf.dat").exists()
        assert not (output_dir / "ptoper.dat").exists()
        manifest = _exported_manifest(output_dir)
        assert "infofcf" in manifest["outputs"]
        assert "ptoper" not in manifest["outputs"]
        assert _with_code(diagnostics, _INFOFCF_UNWRITTEN) == []
        assert _with_code(diagnostics, _PTOPER_VARIES) == []
        assert _with_code(diagnostics, _PTOPER_REMOVED) == []

    def test_case_without_gnl_plants_reports_the_earlier_ptoper_it_deleted(
        self, simulated_case_dir: Path, synthetic_source: SourceDeck, tmp_path: Path
    ) -> None:
        _rewrite_gnl_lead(simulated_case_dir, None)
        output_dir = tmp_path / "dessem_fcf"
        earlier = _earlier_ptoper(output_dir)

        result, diagnostics = _run_export_on_policy(
            simulated_case_dir,
            replace(synthetic_source, gnl_thermals=()),
            output_dir,
            _make_pools_dict(),
            _make_manifest(),
        )

        assert result == 0
        assert not earlier.exists()
        assert (output_dir / "infofcf.dat").exists()
        assert _with_code(diagnostics, _INFOFCF_UNWRITTEN) == []
        [removed] = _with_code(diagnostics, _PTOPER_REMOVED)
        assert removed.severity is dx.Severity.INFO
        assert removed.title == "Earlier ptoper.dat deleted"
        assert "--force" in removed.summary
        assert "no GNL plant" in removed.summary


def _delete_scenario_summary(case_dir: Path) -> None:
    (case_dir / "output" / "simulation" / "scenario_summary.parquet").unlink()


def _mark_simulation_failed(case_dir: Path) -> None:
    metadata = case_dir / "output" / "simulation" / "metadata.json"
    metadata.write_text(
        json.dumps({"status": "failed", "scenarios": {"failed": 0}}), encoding="utf-8"
    )


def _rewrite_bus_rows(
    case_dir: Path, rewrite: Callable[[dict[str, Any]], dict[str, Any]]
) -> None:
    output = case_dir / "output"
    for partition in sorted(
        (output / "simulation" / "buses").glob("scenario_id=*/data.parquet")
    ):
        scenario = int(partition.parent.name.removeprefix("scenario_id="))
        rows = pq.read_table(partition).to_pylist()
        write_sim_entity_partition(
            output, "buses", scenario, [rewrite(row) for row in rows]
        )


def _price_as_text(case_dir: Path) -> None:
    _rewrite_bus_rows(case_dir, lambda row: {**row, "spot_price": "n/a"})


def _drop_price_columns(case_dir: Path) -> None:
    _rewrite_bus_rows(
        case_dir,
        lambda row: {
            name: value for name, value in row.items() if name != "spot_price"
        },
    )


class TestExportDiagnostics:
    """No export emits a report diagnostic: the simulation is checked for completeness before the weights and means are read."""

    @pytest.mark.parametrize(
        ("case_fixture", "damage", "written"),
        [
            pytest.param("simulated_case_dir", None, True, id="complete"),
            pytest.param("synthetic_case_dir", None, False, id="absent"),
            pytest.param(
                "simulated_case_dir", _corrupt_bus_partition, False, id="unreadable"
            ),
            pytest.param("simulated_case_dir", _price_as_text, False, id="wrong_type"),
            pytest.param(
                "simulated_case_dir",
                _delete_scenario_summary,
                False,
                id="no_summary",
            ),
            pytest.param(
                "simulated_case_dir",
                _drop_price_columns,
                False,
                id="no_price_columns",
            ),
            pytest.param(
                "simulated_case_dir", _drop_first_bus_row, False, id="missing_row"
            ),
            pytest.param(
                "simulated_case_dir",
                _mark_simulation_failed,
                False,
                id="failed_status",
            ),
        ],
    )
    def test_export_emits_no_report_diagnostic(
        self,
        request: pytest.FixtureRequest,
        synthetic_source: SourceDeck,
        tmp_path: Path,
        case_fixture: str,
        damage: Callable[[Path], object] | None,
        written: bool,
    ) -> None:
        case_dir: Path = request.getfixturevalue(case_fixture)
        if damage is not None:
            damage(case_dir)
        output_dir = tmp_path / "dessem_fcf"

        result, diagnostics = _run_export_on_policy(
            case_dir, synthetic_source, output_dir, _make_pools_dict(), _make_manifest()
        )

        assert result == 0
        assert [
            d.code
            for d in diagnostics
            if d.code == "scenario-probabilities-missing"
            or d.code.startswith("report-")
        ] == []
        assert (output_dir / "infofcf.dat").exists() is written
        assert (output_dir / "ptoper.dat").exists() is written
        assert len(_with_code(diagnostics, _INFOFCF_UNWRITTEN)) == (0 if written else 1)
