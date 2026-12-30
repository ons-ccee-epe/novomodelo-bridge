"""Tests for the shared Novomodelo-I/O seam (``novomodelo_bridge.novomodelo.case_io``).

Pins the contract that the dashboard and the results comparator resolve hydro
productivity through the SAME per-hydro cascade, so the two products never
report a different ρ for the same converted case.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.dashboard.data import load_hydro_metadata
from novomodelo_bridge.novomodelo.case_io import (
    read_conversion_bridge_version,
    resolve_hydro_productivities,
)
from novomodelo_bridge.novomodelo.readers import read_novomodelo_hydro_metadata
from tests.conftest import hydro_with_group


def _build_case(case_dir: Path) -> None:
    """Lay out a case where hydro 0 is in the parquet and hydro 1 is not.

    hydro 1 is absent from hydro_energy_productivity.parquet but present in
    hydro_production_models.json: the parquet is present overall but misses
    that id.
    """
    system = case_dir / "system"
    system.mkdir(parents=True, exist_ok=True)
    (case_dir / "output").mkdir(parents=True, exist_ok=True)

    hydros = {
        "hydros": [
            hydro_with_group(0, 0, name="H0"),
            hydro_with_group(1, 0, name="H1"),
        ]
    }
    (system / "hydros.json").write_text(json.dumps(hydros), encoding="utf-8")

    # Parquet has a row for hydro 0 only (NULL stage_id default).
    table = pa.table(
        {
            "hydro_id": pa.array([0], pa.int32()),
            "stage_id": pa.array([None], pa.int32()),
            "equivalent_productivity_mw_per_m3s": pa.array([0.5], pa.float64()),
        }
    )
    pq.write_table(table, system / "hydro_energy_productivity.parquet")

    # production_models supplies hydro 1's productivity.
    pm = {
        "production_models": [
            {"hydro_id": 1, "stage_ranges": [{"productivity_mw_per_m3s": 0.7}]}
        ]
    }
    (system / "hydro_production_models.json").write_text(
        json.dumps(pm), encoding="utf-8"
    )


def test_resolve_cascade_is_per_hydro(tmp_path: Path) -> None:
    """hydro 0 -> parquet (0.5); hydro 1 -> production_models (0.7): the
    fallback is per-hydro, not whole-dict."""
    case_dir = tmp_path / "case"
    _build_case(case_dir)
    with (case_dir / "system" / "hydros.json").open(encoding="utf-8") as f:
        hydros = json.load(f)["hydros"]

    prods = resolve_hydro_productivities(case_dir, hydros)
    assert prods[0] == 0.5
    assert prods[1] == 0.7


def test_dashboard_and_comparator_agree_on_productivity(tmp_path: Path) -> None:
    """The two reader layers report identical ρ for every hydro."""
    case_dir = tmp_path / "case"
    _build_case(case_dir)

    comparator = read_novomodelo_hydro_metadata(case_dir / "output")
    dashboard = load_hydro_metadata(case_dir)

    for hid in (0, 1):
        assert (
            comparator[hid]["productivity_mw_per_m3s"] == dashboard[hid]["productivity"]
        )
    assert dashboard[1]["productivity"] == 0.7
    assert comparator[1]["productivity_mw_per_m3s"] == 0.7


class TestReadConversionBridgeVersion:
    @pytest.mark.parametrize(
        ("content", "version"),
        [
            ('{"bridge_version": "0.23.1"}', "0.23.1"),
            (None, None),
            ("{", None),
            ("[]", None),
            ('{"bridge_version": 24}', None),
            ("[" * 100_000 + "]" * 100_000, None),
        ],
        ids=[
            "recorded",
            "absent",
            "not-json",
            "not-an-object",
            "not-text",
            "nested-too-deeply",
        ],
    )
    def test_only_a_recorded_text_version_is_returned(
        self, tmp_path: Path, content: str | None, version: str | None
    ) -> None:
        if content is not None:
            path = tmp_path / "conversion_manifest.json"
            path.write_text(content, encoding="utf-8")

        with dx.collect() as found:
            assert read_conversion_bridge_version(tmp_path) == version

        assert found == []
