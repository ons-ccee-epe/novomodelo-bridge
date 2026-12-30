"""Unit tests for the NEWAVE results comparators, on hand-built frames and the mini
deck."""

from __future__ import annotations

import polars as pl
import pytest

from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.dataset import NEWAVE_SOURCES
from novomodelo_bridge.comparators.model import PercentileData
from novomodelo_bridge.comparators.newave.results import (
    _compare_buses,
    _compare_thermals,
    _nwlistop_net_import,
)
from novomodelo_bridge.core.summary_counts import footer_counts
from novomodelo_bridge.newave.case import NewaveCase
from tests.conftest import NEWAVE_MINI_DECK


class TestCompareThermals:
    def test_compares_the_total_generation_whatever_the_row_order(self) -> None:
        nw_thermal = pl.DataFrame(
            {
                "reference_code": [1, 1, 1],
                "stage": [9, 9, 9],
                "variable": ["GTERMTOT", "GTERM", "GTMIN"],
                "value": [626.3, 116.48, 509.82],
            }
        )
        novomodelo_thermal = pl.DataFrame(
            {"entity_id": [0], "stage_id": [0], "generation_mw": [600.0]}
        )

        results = _compare_thermals(
            nw_thermal, novomodelo_thermal, {1: "ANGRA 1"}, {0: {"name": "ANGRA 1"}}
        )

        assert [(r.stage, r.reference_value) for r in results] == [
            (0, pytest.approx(626.3))
        ]

    def test_only_the_months_both_runs_have_are_compared(self) -> None:
        """NEWAVE publishes months a shorter case does not have."""
        nw_thermal = pl.DataFrame(
            {
                "reference_code": [1, 1, 1],
                "stage": [9, 10, 11],
                "variable": ["GTERMTOT"] * 3,
                "value": [100.0, 110.0, 120.0],
            }
        )
        novomodelo_thermal = pl.DataFrame(
            {"entity_id": [0, 0], "stage_id": [0, 1], "generation_mw": [100.0, 111.0]}
        )

        results = _compare_thermals(
            nw_thermal, novomodelo_thermal, {1: "ANGRA 1"}, {0: {"name": "ANGRA 1"}}
        )

        assert [r.stage for r in results] == [0, 1]
        dataset = build_results_dataset(results, PercentileData(), 0.05, NEWAVE_SOURCES)
        assert footer_counts(dataset.metadata) == (2, {"thermal": 2})


def _intercambio(rows: list[tuple[int, int, int, float]]) -> pl.DataFrame:
    """NWLISTOP pair flows ``(from, to, stage, MW)``, signed from -> to."""
    frm, to, stage, value = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "from_submarket_code": list(frm),
            "to_submarket_code": list(to),
            "stage": list(stage),
            "value": list(value),
        }
    )


class TestNwlistopNetImport:
    def test_a_subsystem_imports_its_inflows_less_its_outflows(self) -> None:
        # SE (1) sends 300 MW to NE (3) and receives 100 MW from S (2); NE
        # sends 50 MW back to FC (11).
        pairs = _intercambio([(1, 3, 3, 300.0), (1, 2, 3, -100.0), (3, 11, 3, 50.0)])

        net_import = _nwlistop_net_import(pairs)

        assert net_import.rows() == [
            (1, 3, -200.0),
            (2, 3, -100.0),
            (3, 3, 250.0),
            (11, 3, 50.0),
        ]


class TestCompareBusesNetImport:
    def test_rows_take_the_medias_stage_offset_and_skip_buses_without_load(
        self,
    ) -> None:
        nw_system = pl.DataFrame(
            {
                "reference_code": [1, 1, 11, 11],
                "stage": [3, 4, 3, 4],
                "variable": ["CMO"] * 4,
                "value": [100.0, 110.0, 0.0, 0.0],
            }
        )
        nw_net_import = pl.DataFrame(
            {
                "reference_code": [1, 1, 11, 11],
                "stage": [3, 4, 3, 4],
                "value": [-200.0, -150.0, 50.0, 40.0],
            }
        )
        novomodelo_bus = pl.DataFrame(
            {
                "entity_id": [0, 0, 1, 1],
                "stage_id": [0, 1, 0, 1],
                "spot_price": [101.0, 111.0, 0.0, 0.0],
                "deficit_mw": [0.0, 0.0, 0.0, 0.0],
                "net_import_mw": [-190.0, -150.0, None, None],
            }
        )

        results = _compare_buses(
            nw_system,
            novomodelo_bus,
            {1: "SUDESTE", 11: "NOFICT1"},
            {0: {"name": "SUDESTE"}, 1: {"name": "NOFICT1"}},
            nw_net_import,
        )

        assert [
            (r.entity_name, r.stage, r.reference_value, r.novomodelo_value)
            for r in results
            if r.variable == "net_import_mw"
        ] == [("SUDESTE", 0, -200.0, -190.0), ("SUDESTE", 1, -150.0, -150.0)]


_RECORD_FIELDS = (
    "study_months",
    "deck_study_months",
    "transition_month",
    "deck_study_end_month",
    "post_study_months",
    "deck_post_study_months",
    "case_end_month",
)


class TestStudyHorizonRecord:
    @pytest.mark.parametrize(
        ("study_months", "post_study_months", "expected"),
        [
            pytest.param(
                None,
                None,
                (53, 53, "2031-01", "2030-12", 60, 60, "2035-12"),
                id="deck",
            ),
            pytest.param(
                None,
                0,
                (53, 53, "2031-01", "2030-12", 0, 60, "2030-12"),
                id="no-post-study",
            ),
            pytest.param(
                36,
                18,
                (36, 53, "2029-08", "2030-12", 18, 60, "2031-01"),
                id="n36-q18-part-year",
            ),
            pytest.param(
                36,
                None,
                (36, 53, "2029-08", "2030-12", 60, 60, "2034-07"),
                id="n36-deck-post-study",
            ),
            pytest.param(
                None,
                66,
                (53, 53, "2031-01", "2030-12", 66, 60, "2036-06"),
                id="null-q66",
            ),
        ],
    )
    def test_the_record_follows_the_case_horizon(
        self,
        study_months: int | None,
        post_study_months: int | None,
        expected: tuple[object, ...],
    ) -> None:
        from novomodelo_bridge.comparators.newave.results import study_horizon_record

        case = NewaveCase.from_directory(
            NEWAVE_MINI_DECK,
            study_months=study_months,
            post_study_months=post_study_months,
        )

        record = study_horizon_record(case)

        assert record.to_dict() == dict(zip(_RECORD_FIELDS, expected, strict=True))
