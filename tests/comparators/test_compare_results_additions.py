"""Unit tests for the operative-data additions to ``compare results``.

Covers per-plant extras + bounds, system spillage in MWmes, and line interchange
comparison — without spinning up a real Novomodelo or the source model
case.
"""

from __future__ import annotations

import polars as pl
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    CodedEntity,
    LineAlignment,
    LineEnds,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.comparators.model import ResultComparison, SideValue
from novomodelo_bridge.comparators.newave.alignment import line_entity_ids
from novomodelo_bridge.comparators.newave.results import (
    _compare_lines,
    _compare_system_spillage,
)

# ---------------------------------------------------------------------------
# system spillage comparison
# ---------------------------------------------------------------------------


class TestCompareSystemSpillage:
    def test_emits_three_variables_per_stage(self) -> None:
        nw_sin = pl.DataFrame(
            {
                "newave_code": [0, 0, 0],
                "stage": [9, 9, 9],
                "variable": ["VERTOT", "VERTcont", "VERTfio"],
                "value": [1000.0, 800.0, 200.0],
            }
        )
        novomodelo_spill = pl.DataFrame(
            {
                "stage_id": [0],
                "total_mw": [950.0],
                "reservoir_mw": [800.0],
                "rorov_mw": [150.0],
            }
        )
        out = _compare_system_spillage(nw_sin, novomodelo_spill)
        variables = {r.variable for r in out}
        assert variables == {
            "spill_energy_total_mw",
            "spill_energy_reservoir_mw",
            "spill_energy_rorov_mw",
        }
        assert all(r.entity_type == "system_spillage" for r in out)
        assert all(r.stage == 0 for r in out)
        total = next(r for r in out if r.variable == "spill_energy_total_mw")
        assert total.newave_value == 1000.0
        assert total.novomodelo_value == 950.0
        assert total.abs_diff == pytest.approx(50.0)

    def test_empty_inputs_return_no_rows(self) -> None:
        empty_sin = pl.DataFrame(
            schema={
                "newave_code": pl.Int64,
                "stage": pl.Int64,
                "variable": pl.Utf8,
                "value": pl.Float64,
            }
        )
        empty_novomodelo = pl.DataFrame(
            schema={
                "stage_id": pl.Int64,
                "total_mw": pl.Float64,
                "reservoir_mw": pl.Float64,
                "rorov_mw": pl.Float64,
            }
        )
        assert _compare_system_spillage(empty_sin, empty_novomodelo) == []


# ---------------------------------------------------------------------------
# line comparison engine
# ---------------------------------------------------------------------------


def _interchange(*rows: tuple[int, int, int, float]) -> pl.DataFrame:
    """``(from, to, stage, value)`` rows of the NWLISTOP interchange files."""
    return pl.DataFrame(
        [list(row) for row in rows],
        schema={
            "from_submarket_code": pl.Int64,
            "to_submarket_code": pl.Int64,
            "stage": pl.Int64,
            "value": pl.Float64,
        },
        orient="row",
    )


def _line_means(*rows: tuple[int, int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        [list(row) for row in rows],
        schema={
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "net_flow_mw": pl.Float64,
        },
        orient="row",
    )


def _lines(deck: list[LineEnds], case: list[LineEnds]) -> LineAlignment:
    buses = [CodedEntity(code, "") for code in (1, 2, 3)]
    return align_lines(deck, case, align_by_code("bus", buses, buses))


_DECK_1_2 = LineEnds(0, "1_2", 1, 2)


class TestCompareLines:
    def test_a_pair_is_compared_in_the_case_direction(self) -> None:
        out, one_sided = _compare_lines(
            _interchange((1, 2, 9, 100.0), (1, 2, 10, -50.0)),
            _line_means((0, 0, 99.5), (0, 1, -48.0)),
            _lines([_DECK_1_2], [LineEnds(0, "1_2", 1, 2)]),
            nw_offset=9,
        )

        assert one_sided == []
        assert [
            (r.entity_type, r.variable, r.stage, r.newave_value, r.novomodelo_value)
            for r in out
        ] == [
            ("line", "net_flow_mw", 0, 100.0, 99.5),
            ("line", "net_flow_mw", 1, -50.0, -48.0),
        ]

    def test_a_line_the_case_stores_reversed_negates_the_newave_flow(self) -> None:
        out, _ = _compare_lines(
            _interchange((1, 2, 9, 100.0)),
            _line_means((7, 0, -99.0)),
            _lines([_DECK_1_2], [LineEnds(7, "2_1", 2, 1)]),
            nw_offset=9,
        )

        assert [
            (r.entity_name, r.newave_code, r.novomodelo_id, r.newave_value) for r in out
        ] == [("1_2", 1, 7, -100.0)]

    def test_a_file_written_from_the_target_bus_is_negated(self) -> None:
        out, _ = _compare_lines(
            _interchange((2, 1, 9, 100.0)),
            _line_means((0, 0, -99.0)),
            _lines([_DECK_1_2], [LineEnds(0, "1_2", 1, 2)]),
            nw_offset=9,
        )

        assert [r.newave_value for r in out] == [-100.0]

    def test_pre_study_stages_filtered_via_offset(self) -> None:
        # int*.out emits Jan-Aug pre-study with zero values; offset = 9
        # must shift them to stage_0based < 0 so they are dropped.
        out, _ = _compare_lines(
            _interchange((1, 2, 1, 0.0), (1, 2, 8, 0.0), (1, 2, 9, 100.0)),
            _line_means((0, 0, 99.0)),
            _lines([_DECK_1_2], [LineEnds(0, "1_2", 1, 2)]),
            nw_offset=9,
        )

        assert [(r.stage, r.newave_value) for r in out] == [(0, 100.0)]

    def test_a_line_only_one_side_has_keeps_its_own_flow(self) -> None:
        lines = _lines(
            [LineEnds(0, "1_3", 1, 3), LineEnds(1, "1_2", 1, 2)],
            [LineEnds(0, "1_2", 1, 2), LineEnds(1, "2_3", 2, 3)],
        )
        results, one_sided = _compare_lines(
            _interchange((1, 2, 9, 100.0), (1, 3, 9, 30.0)),
            _line_means((0, 0, 99.0), (1, 0, 20.0)),
            lines,
            nw_offset=9,
        )

        assert sorted(line_entity_ids(lines).values()) == [0, 1, 2]
        assert [(r.entity_name, r.novomodelo_id) for r in results] == [("1_2", 0)]
        assert one_sided == [
            SideValue("line", 2, "1_3", 0, "net_flow_mw", "reference", 30.0),
            SideValue("line", 1, "2_3", 0, "net_flow_mw", "compared", 20.0),
        ]

        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData

        dataset = build_results_dataset(
            results, PercentileData(), 1e-2, one_sided=one_sided
        )
        assert dataset is not None


# ---------------------------------------------------------------------------
# End-to-end smoke: HTML report contains new sections and tabs
# ---------------------------------------------------------------------------


class TestHtmlReportNewSections:
    def test_renders_new_tab_and_sections(self) -> None:
        from novomodelo_bridge.comparators.analyze import build_results_dataset
        from novomodelo_bridge.comparators.model import PercentileData
        from novomodelo_bridge.comparators.report_builder import (
            build_comparison_report,
        )

        results = [
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="evaporation_m3s",
                newave_value=5.0,
                novomodelo_value=4.8,
                abs_diff=0.2,
                rel_diff=0.04,
            ),
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="total_inflow_m3s",
                newave_value=200.0,
                novomodelo_value=195.0,
                abs_diff=5.0,
                rel_diff=0.025,
            ),
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="outflow_m3s",
                newave_value=180.0,
                novomodelo_value=178.0,
                abs_diff=2.0,
                rel_diff=0.011,
            ),
            ResultComparison(
                entity_type="hydro",
                entity_name="PLANT_A",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="withdrawal_m3s",
                newave_value=10.0,
                novomodelo_value=10.0,
                abs_diff=0.0,
                rel_diff=0.0,
            ),
            ResultComparison(
                entity_type="line",
                entity_name="SE-S",
                newave_code=1,
                novomodelo_id=0,
                stage=0,
                variable="net_flow_mw",
                newave_value=100.0,
                novomodelo_value=99.0,
                abs_diff=1.0,
                rel_diff=0.01,
            ),
            ResultComparison(
                entity_type="system_spillage",
                entity_name="SIN",
                newave_code=0,
                novomodelo_id=0,
                stage=0,
                variable="spill_energy_total_mw",
                newave_value=1000.0,
                novomodelo_value=950.0,
                abs_diff=50.0,
                rel_diff=0.05,
            ),
        ]
        pctiles = PercentileData(
            novomodelo_spillage_energy=pl.DataFrame(
                {
                    "stage_id": [0],
                    "total_mw": [950.0],
                    "reservoir_mw": [800.0],
                    "rorov_mw": [150.0],
                }
            ),
            line_meta=[
                {
                    "id": 0,
                    "name": "SE-S",
                    "source_bus_id": 0,
                    "target_bus_id": 1,
                    "capacity": {"direct_mw": 1000.0, "reverse_mw": 800.0},
                }
            ],
            line_bounds=pl.DataFrame(),
        )
        dataset = build_results_dataset(results, pctiles, 0.05)
        html = build_comparison_report(dataset)
        # New tab registered
        assert "tab-network" in html
        # Network tab content
        assert "Line Net Flow" in html
        # Hydro Operation now uses per-bus facets.
        assert "Storage by Bus" in html
        # Hydro Details new variables.
        assert "Evaporation" in html
        assert "Total Inflow / QAFLUH" in html
        assert "Water Withdrawal" in html
        assert "Total Outflow" in html
