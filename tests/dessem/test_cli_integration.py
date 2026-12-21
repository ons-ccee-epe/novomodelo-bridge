"""Integration tests for dessem FCF export CLI commands."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from novomodelo_bridge.cli.app import app
from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
    AffinePieceRecord,
    EntitySlotRecord,
    ManifestEdgeRecord,
    ManifestNodeRecord,
    PolicyCheckpoint,
    PolicyManifest,
    StageCutPool,
)
from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck

runner = CliRunner()


def _make_manifest() -> PolicyManifest:
    """Create a synthetic manifest."""
    n_pools = 4
    n_stages = 3
    nodes = [
        ManifestNodeRecord(id=i, stage_id=min(i, n_stages - 1), pool_id=i)
        for i in range(n_pools)
    ]
    edges = [
        ManifestEdgeRecord(source_id=i, target_id=i + 1, probability=1.0)
        for i in range(3)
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


def _make_slots() -> tuple[EntitySlotRecord, ...]:
    """Create synthetic entity slots."""
    sentinel = -2147483648
    return tuple(
        EntitySlotRecord(
            entity_type=0,
            entity_id=i + 101,
            subindex=0,
            was_active=True,
            reference_date=sentinel,
            interval_start=sentinel,
            interval_end=sentinel,
        )
        for i in range(3)
    )


def _make_pool(pool_id: int) -> StageCutPool:
    """Create a synthetic pool."""
    slots = _make_slots()
    pieces = []
    for i in range(5):
        coef = np.array([100.0 + i + j for j in range(len(slots))], dtype=np.float64)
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
        node_id=pool_id,
        graph_stage_id=pool_id,
        state_dimension=len(slots),
        capacity=100,
        warm_start_count=0,
        populated_count=len(pieces),
        cost_scale_factor=1.0,
        slots=slots,
        pieces=tuple(pieces),
    )


def _make_pools_dict() -> dict[int, StageCutPool]:
    """Create pools dict without terminal pool."""
    # 3 trunk pools for stages 0, 1, 2 (terminal pool 3 not loaded)
    return {i: _make_pool(i) for i in range(3)}


class TestExportDessemCli:
    """Tests for the export dessem CLI command."""

    @pytest.fixture
    def deck_dir(self, synthetic_source: SourceDeck) -> Iterator[Path]:
        """A deck directory whose reading yields `synthetic_source`."""
        synthetic_source.directory.mkdir()
        with patch(
            "novomodelo_bridge.cli.export.read_source_deck",
            return_value=synthetic_source,
        ):
            yield synthetic_source.directory

    @pytest.fixture
    def sb_deck_dir(self, sb_source: SourceDeck) -> Iterator[Path]:
        """A deck directory whose reading yields `sb_source`."""
        sb_source.directory.mkdir()
        with patch(
            "novomodelo_bridge.cli.export.read_source_deck",
            return_value=sb_source,
        ):
            yield sb_source.directory

    def test_help_shows_command(self, dumb_terminal: None) -> None:
        """Test that help shows the dessem command."""
        result = runner.invoke(app, ["export", "--help"])
        assert result.exit_code == 0
        assert "dessem" in result.stdout

    def test_dessem_help(self, dumb_terminal: None) -> None:
        """Test dessem command help."""
        result = runner.invoke(app, ["export", "dessem", "--help"])
        assert result.exit_code == 0
        usage = result.stdout.index("MEDIUM_TERM_DIR")
        assert usage < result.stdout.index("DECOMP_DIR", usage)
        assert result.stdout.index("DECOMP_DIR", usage) < result.stdout.index(
            "CASE_DIR", usage
        )
        assert "--revision" not in result.stdout
        assert "--hydro-codes" not in result.stdout
        assert "--output" in result.stdout
        assert "--force" in result.stdout
        assert "--include-terminal" in result.stdout

    def test_missing_case_dir(
        self, tmp_path: Path, deck_dir: Path, medium_term_dir: Path
    ) -> None:
        """Test error when case directory doesn't exist."""
        result = runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(deck_dir),
                str(tmp_path / "nonexistent"),
            ],
        )
        assert result.exit_code == 1
        assert "case directory" in result.stderr
        assert "Re-run novomodelo" in result.stderr

    def test_missing_deck_argument_is_a_usage_error(
        self, synthetic_case_dir: Path, medium_term_dir: Path
    ) -> None:
        result = runner.invoke(
            app, ["export", "dessem", str(medium_term_dir), str(synthetic_case_dir)]
        )

        assert result.exit_code == 2

    def test_missing_deck_dir(
        self, synthetic_case_dir: Path, tmp_path: Path, medium_term_dir: Path
    ) -> None:
        result = runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(tmp_path / "nonexistent"),
                str(synthetic_case_dir),
            ],
        )

        assert result.exit_code == 1
        assert "DECOMP deck directory" in result.stderr
        assert "Check the named file or directory exists." in result.stderr

    def test_directory_without_a_deck_fails(
        self, synthetic_case_dir: Path, tmp_path: Path, medium_term_dir: Path
    ) -> None:
        not_a_deck = tmp_path / "not_a_deck"
        not_a_deck.mkdir()

        result = runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(not_a_deck),
                str(synthetic_case_dir),
            ],
        )

        assert result.exit_code == 1
        assert "caso.dat" in result.stderr

    def test_deck_the_case_was_not_converted_from_fails(
        self,
        decomp_mini_deck: Path,
        synthetic_case_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        result = runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(decomp_mini_deck),
                str(synthetic_case_dir),
                "--output",
                str(tmp_path / "output"),
                "--json",
            ],
        )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        mismatch = verdict["diagnostics"][-1]
        assert mismatch["code"] == "case-deck-mismatch"
        assert "hydro plants and the case holds" in mismatch["summary"]
        assert "the deck the case was converted from" in mismatch["remediation"]

    def test_successful_export(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test successful export with mocked pipeline."""
        output_dir = tmp_path / "output"
        mock_manifest = _make_manifest()
        mock_pools = _make_pools_dict()

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            result = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                ],
            )

        assert result.exit_code == 0
        assert (output_dir / "mapcut.rv0").exists()
        assert (output_dir / "cortdeco.rv0").exists()
        assert (output_dir / "export_manifest.json").exists()

    def test_outputs_exist_without_force(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test error when outputs exist and --force not provided."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "mapcut.rv0").write_bytes(b"\x00")

        result = runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(deck_dir),
                str(synthetic_case_dir),
                "--output",
                str(output_dir),
                "--json",
            ],
        )

        assert result.exit_code == 1
        [diagnostic] = json.loads(result.stdout)["diagnostics"]
        assert diagnostic["code"] == "output-exists"
        assert diagnostic["summary"] == f"'{output_dir}' already holds mapcut.rv0."
        assert "--force" in diagnostic["remediation"]
        assert (output_dir / "mapcut.rv0").read_bytes() == b"\x00"

    def test_force_overwrites(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test that --force allows overwriting existing outputs."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "mapcut.rv0").write_bytes(b"\x00")

        mock_manifest = _make_manifest()
        mock_pools = _make_pools_dict()

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            result = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                    "--force",
                ],
            )

        assert result.exit_code == 0

    def test_folder_with_only_infofcf_needs_force(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        earlier = output_dir / "infofcf.dat"
        earlier.write_bytes(b"earlier")

        refused = self._invoke_json(
            medium_term_dir, deck_dir, synthetic_case_dir, output_dir
        )

        assert refused.exit_code == 1
        [diagnostic] = json.loads(refused.stdout)["diagnostics"]
        assert diagnostic["code"] == "output-exists"
        assert diagnostic["summary"] == f"'{output_dir}' already holds infofcf.dat."
        assert "--force" in diagnostic["remediation"]
        assert earlier.read_bytes() == b"earlier"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            forced = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                    "--force",
                ],
            )

        assert forced.exit_code == 0
        assert not earlier.exists()

    def test_folder_with_only_ptoper_needs_force(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        earlier = output_dir / "ptoper.dat"
        earlier.write_bytes(b"earlier")

        refused = self._invoke_json(
            medium_term_dir, deck_dir, synthetic_case_dir, output_dir
        )

        assert refused.exit_code == 1
        [diagnostic] = json.loads(refused.stdout)["diagnostics"]
        assert diagnostic["code"] == "output-exists"
        assert diagnostic["summary"] == f"'{output_dir}' already holds ptoper.dat."
        assert "--force" in diagnostic["remediation"]
        assert earlier.read_bytes() == b"earlier"

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            forced = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                    "--force",
                ],
            )

        assert forced.exit_code == 0
        assert not earlier.exists()

    def test_default_output_dir(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test that default output is CASE_DIR/dessem_fcf/."""
        mock_manifest = _make_manifest()
        mock_pools = _make_pools_dict()

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            result = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                ],
            )

        assert result.exit_code == 0
        default_output = synthetic_case_dir / "dessem_fcf"
        assert default_output.exists()
        assert (default_output / "mapcut.rv0").exists()

    def test_audit_csv_flag_emits_csvs(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test that --audit-csv emits eco/ and content/ directories."""
        output_dir = tmp_path / "output"
        mock_manifest = _make_manifest()
        mock_pools = _make_pools_dict()

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            result = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                    "--audit-csv",
                ],
            )

        assert result.exit_code == 0
        assert (output_dir / "eco").is_dir()
        assert (output_dir / "content").is_dir()

    def test_no_audit_csv_by_default(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        """Test that eco/ and content/ are NOT emitted without --audit-csv."""
        output_dir = tmp_path / "output"
        mock_manifest = _make_manifest()
        mock_pools = _make_pools_dict()

        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as mock_read,
        ):
            mock_read.return_value = PolicyCheckpoint(mock_manifest, mock_pools)

            result = runner.invoke(
                app,
                [
                    "export",
                    "dessem",
                    str(medium_term_dir),
                    str(deck_dir),
                    str(synthetic_case_dir),
                    "--output",
                    str(output_dir),
                ],
            )

        assert result.exit_code == 0
        assert not (output_dir / "eco").exists()
        assert not (output_dir / "content").exists()

    def _invoke_json(
        self, medium_term_dir: Path, deck: Path, case_dir: Path, output_dir: Path
    ):
        return runner.invoke(
            app,
            [
                "export",
                "dessem",
                str(medium_term_dir),
                str(deck),
                str(case_dir),
                "--output",
                str(output_dir),
                "--json",
            ],
        )

    def test_json_success_emits_one_ok_verdict(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        output_dir = tmp_path / "output"
        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = self._invoke_json(
                medium_term_dir, deck_dir, synthetic_case_dir, output_dir
            )

        assert result.exit_code == 0
        verdict = json.loads(result.stdout)
        assert verdict["command"] == "export dessem"
        assert verdict["status"] == "ok"
        assert verdict["summary"] == {"output_dir": str(output_dir), "revision": "rv0"}

    def test_json_export_failure_emits_one_error_verdict(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        from novomodelo_bridge.dessem.exporters.fcf.core.reader import PolicyFormatError

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.side_effect = PolicyFormatError("no checkpoint here")
            result = self._invoke_json(
                medium_term_dir, deck_dir, synthetic_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        errors = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert [d["code"] for d in errors] == ["dessem-fcf-export-failed"]
        assert errors[0]["summary"] == "no checkpoint here"

    def test_json_without_simulation_is_ok_with_a_warning(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        output_dir = tmp_path / "output"
        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = self._invoke_json(
                medium_term_dir, deck_dir, synthetic_case_dir, output_dir
            )

        assert result.exit_code == 0
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "ok"
        assert verdict["summary"] == {"output_dir": str(output_dir), "revision": "rv0"}
        [unwritten] = [
            d
            for d in verdict["diagnostics"]
            if d["code"] == "dessem-fcf-infofcf-unwritten"
        ]
        assert unwritten["severity"] == "warning"
        assert not (output_dir / "infofcf.dat").exists()

    def test_json_infofcf_failure_emits_one_error_verdict(
        self,
        simulated_case_dir: Path,
        sb_deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_infofcf",
                side_effect=OSError("no space left on device"),
            ),
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = self._invoke_json(
                medium_term_dir, sb_deck_dir, simulated_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        errors = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert [d["code"] for d in errors] == ["dessem-fcf-export-failed"]
        assert errors[0]["summary"] == "no space left on device"
        assert errors[0]["notes"] == ["Failed step: write infofcf.dat"]

    def test_json_ptoper_failure_emits_one_error_verdict(
        self,
        simulated_case_dir: Path,
        sb_deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        with (
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
            ) as read,
            patch(
                "novomodelo_bridge.dessem.exporters.fcf.pipeline.write_ptoper",
                side_effect=OSError("no space left on device"),
            ),
        ):
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = self._invoke_json(
                medium_term_dir, sb_deck_dir, simulated_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        errors = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert [d["code"] for d in errors] == ["dessem-fcf-export-failed"]
        assert errors[0]["summary"] == "no space left on device"
        assert errors[0]["notes"] == ["Failed step: write ptoper.dat"]

    def test_json_input_read_failure_emits_export_failed(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        (synthetic_case_dir / "initial_conditions.json").unlink()

        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as read:
            read.return_value = PolicyCheckpoint(_make_manifest(), _make_pools_dict())
            result = self._invoke_json(
                medium_term_dir, deck_dir, synthetic_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        errors = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert [d["code"] for d in errors] == ["dessem-fcf-export-failed"]
        assert "initial_conditions.json" in errors[0]["summary"]

    def test_json_deck_with_an_empty_hydro_registry_is_a_field_parse_error(
        self,
        decomp_mini_deck: Path,
        synthetic_case_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        (deck / "hidr.dat").write_bytes(b"")

        with pytest.warns(UserWarning):
            result = self._invoke_json(
                medium_term_dir, deck, synthetic_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        [error] = verdict["diagnostics"]
        assert error["code"] == "source-field-parse"
        assert error["summary"].startswith("hidr.dat holds no hydro plant records")

    def test_json_output_path_that_is_a_file_emits_export_failed(
        self,
        synthetic_case_dir: Path,
        deck_dir: Path,
        tmp_path: Path,
        medium_term_dir: Path,
    ) -> None:
        output_dir = tmp_path / "output"
        output_dir.write_text("not a directory", encoding="utf-8")

        result = self._invoke_json(
            medium_term_dir, deck_dir, synthetic_case_dir, output_dir
        )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        errors = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert [d["code"] for d in errors] == ["dessem-fcf-export-failed"]
        assert errors[0]["notes"] == ["Failed step: create the output directory"]

    def test_json_missing_deck_dir_is_a_missing_source(
        self, deck_dir: Path, tmp_path: Path, medium_term_dir: Path
    ) -> None:
        case_dir = tmp_path / "case"
        case_dir.mkdir()
        result = self._invoke_json(
            medium_term_dir, tmp_path / "nonexistent", case_dir, tmp_path / "output"
        )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        [error] = verdict["diagnostics"]
        assert error["code"] == "source-file-missing"
        assert "DECOMP deck directory" in error["summary"]

    def test_json_missing_medium_term_dir_emits_one_error_verdict(
        self, deck_dir: Path, synthetic_case_dir: Path, tmp_path: Path
    ) -> None:
        result = self._invoke_json(
            tmp_path / "nonexistent", deck_dir, synthetic_case_dir, tmp_path / "output"
        )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        [error] = verdict["diagnostics"]
        assert error["code"] == "source-file-missing"
        assert "medium-term case directory" in error["summary"]
        assert error["remediation"] == "Check the named file or directory exists."
        assert not (tmp_path / "output").exists()

    def test_json_medium_term_dir_without_stages_json_fails_the_export(
        self, deck_dir: Path, synthetic_case_dir: Path, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty_medium_term"
        empty.mkdir()
        with patch(
            "novomodelo_bridge.dessem.exporters.fcf.pipeline.read_policy"
        ) as mock_read:
            mock_read.return_value = PolicyCheckpoint(
                _make_manifest(), _make_pools_dict()
            )
            result = self._invoke_json(
                empty, deck_dir, synthetic_case_dir, tmp_path / "output"
            )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        [error] = [d for d in verdict["diagnostics"] if d["severity"] == "error"]
        assert error["code"] == "dessem-fcf-export-failed"
        assert "stages.json" in error["summary"]

    def test_json_missing_case_dir_emits_one_error_verdict(
        self, deck_dir: Path, tmp_path: Path, medium_term_dir: Path
    ) -> None:
        result = self._invoke_json(
            medium_term_dir, deck_dir, tmp_path / "nonexistent", tmp_path / "output"
        )

        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert verdict["status"] == "error"
        [error] = verdict["diagnostics"]
        assert error["code"] == "novomodelo-output-unreadable"
        assert "case directory" in error["summary"]
        assert "does not exist" in error["summary"]
