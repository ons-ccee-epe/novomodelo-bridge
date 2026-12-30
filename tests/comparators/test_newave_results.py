"""Unit tests for the NEWAVE results comparators, on hand-built frames and the mini
deck."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators import report_builder
from novomodelo_bridge.comparators.analyze import build_results_dataset
from novomodelo_bridge.comparators.charts import (
    hydro_aggregate_chart,
    hydro_slack_aggregate_chart,
    hydro_slack_per_bus_chart,
    system_comparison_chart,
    thermal_generation_chart,
)
from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    SystemAlignment,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.comparators.model import PercentileData, SideValue
from novomodelo_bridge.comparators.newave.results import (
    _compare_buses,
    _compare_hydros,
    _compare_medias,
    _compare_thermals,
    _compute_nw_hydro_slacks,
    _EntityMetadata,
    _nwlistop_net_import,
    _reference_min_storage,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.summary_counts import footer_counts
from novomodelo_bridge.newave.case import NewaveCase
from tests.conftest import NEWAVE_MINI_DECK, plotly_payloads


def _thermals(*codes: int) -> Alignment:
    entities = [CodedEntity(code, f"UT {code}") for code in codes]
    return align_by_code("thermal", entities, entities)


class TestCompareThermals:
    def test_compares_the_total_generation_whatever_the_row_order(self) -> None:
        nw_thermal = pl.DataFrame(
            {
                "newave_code": [1, 1, 1],
                "stage": [9, 9, 9],
                "variable": ["GTERMTOT", "GTERM", "GTMIN"],
                "value": [626.3, 116.48, 509.82],
            }
        )
        novomodelo_thermal = pl.DataFrame(
            {"entity_id": [1], "stage_id": [0], "generation_mw": [600.0]}
        )

        results, _, _ = _compare_thermals(nw_thermal, novomodelo_thermal, _thermals(1))

        assert [(r.stage, r.newave_value) for r in results] == [
            (0, pytest.approx(626.3))
        ]

    def test_only_the_months_both_runs_have_are_compared(self) -> None:
        """NEWAVE publishes months a shorter case does not have."""
        nw_thermal = pl.DataFrame(
            {
                "newave_code": [1, 1, 1],
                "stage": [9, 10, 11],
                "variable": ["GTERMTOT"] * 3,
                "value": [100.0, 110.0, 120.0],
            }
        )
        novomodelo_thermal = pl.DataFrame(
            {"entity_id": [1, 1], "stage_id": [0, 1], "generation_mw": [100.0, 111.0]}
        )

        results, _, _ = _compare_thermals(nw_thermal, novomodelo_thermal, _thermals(1))

        assert [r.stage for r in results] == [0, 1]
        dataset = build_results_dataset(results, PercentileData(), 0.05)
        assert footer_counts(dataset.metadata) == (2, {"thermal": 2})

    def test_a_plant_only_one_side_has_keeps_its_own_values(self) -> None:
        nw_thermal = pl.DataFrame(
            {
                "newave_code": [1, 86],
                "stage": [9, 9],
                "variable": ["GTERMTOT"] * 2,
                "value": [100.0, 50.0],
            }
        )
        novomodelo_thermal = pl.DataFrame(
            {"entity_id": [1, 90], "stage_id": [0, 0], "generation_mw": [101.0, 7.0]}
        )
        thermals = align_by_code(
            "thermal",
            [CodedEntity(1, "ANGRA 1", 1), CodedEntity(86, "ST.CRUZ", 2)],
            [CodedEntity(1, "ANGRA 1", 1), CodedEntity(90, "", 3)],
        )

        results, one_sided, _ = _compare_thermals(
            nw_thermal, novomodelo_thermal, thermals
        )

        assert [(r.newave_code, r.novomodelo_id) for r in results] == [(1, 1)]
        assert one_sided == [
            SideValue(
                "thermal", 86, "ST.CRUZ", 0, "generation_mw", "reference", 50.0, 2
            ),
            SideValue("thermal", 90, "90", 0, "generation_mw", "compared", 7.0, 3),
        ]


def _medias_hydro(rows: list[tuple[int, str, float]]) -> pl.DataFrame:
    """MEDIAS-USIH rows ``(code, variable, value)`` of the first study stage."""
    codes, variables, values = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "newave_code": list(codes),
            "stage": [1] * len(rows),
            "variable": list(variables),
            "value": list(values),
        }
    )


def _values(
    one_sided: list[SideValue], code: int
) -> dict[str, tuple[str, float, int | None]]:
    return {
        v.variable: (v.side, v.value, v.bus) for v in one_sided if v.entity_id == code
    }


class TestCompareHydros:
    def test_a_pair_takes_the_deck_name_and_its_code_on_both_sides(self) -> None:
        hydros = align_by_code(
            "hydro", [CodedEntity(6, "FURNAS")], [CodedEntity(6, "FURNAS NOVA")]
        )
        novomodelo = pl.DataFrame(
            {"entity_id": [6], "stage_id": [0], "generation_mw": [900.0]}
        )

        results, one_sided, _ = _compare_hydros(
            _medias_hydro([(6, "GHIDUH", 910.0)]), novomodelo, hydros, {}, {}
        )

        assert [(r.entity_name, r.newave_code, r.novomodelo_id) for r in results] == [
            ("FURNAS", 6, 6)
        ]
        assert one_sided == []

    def test_a_plant_only_newave_has_gets_absolute_storage_at_its_bus(self) -> None:
        hydros = align_by_code("hydro", [CodedEntity(66, "ITAIPU", 1)], [])

        results, one_sided, _ = _compare_hydros(
            _medias_hydro([(66, "VARMUH", 100.0)]),
            pl.DataFrame(),
            hydros,
            {},
            {66: 50.0},
        )

        assert results == []
        assert _values(one_sided, 66) == {"storage_final_hm3": ("reference", 150.0, 1)}

    def test_a_plant_without_a_minimum_volume_has_no_storage(self) -> None:
        hydros = align_by_code("hydro", [CodedEntity(66, "ITAIPU", 1)], [])

        _, one_sided, _ = _compare_hydros(
            _medias_hydro([(66, "VARMUH", 100.0), (66, "GHIDUH", 10.0)]),
            pl.DataFrame(),
            hydros,
            {},
            {},
        )

        assert set(_values(one_sided, 66)) == {"generation_mw"}

    def test_a_plant_only_the_case_has_keeps_its_values_and_productivity(self) -> None:
        hydros = align_by_code("hydro", [], [CodedEntity(302, "NEW PLANT", 2)])
        novomodelo = pl.DataFrame(
            {
                "entity_id": [302],
                "stage_id": [0],
                "generation_mw": [40.0],
                "turbined_m3s": [100.0],
                "storage_final_hm3": [500.0],
            }
        )

        results, one_sided, _ = _compare_hydros(
            _medias_hydro([(6, "GHIDUH", 1.0)]), novomodelo, hydros, {}, {}
        )

        assert results == []
        assert _values(one_sided, 302) == {
            "generation_mw": ("compared", 40.0, 2),
            "turbined_m3s": ("compared", 100.0, 2),
            "storage_final_hm3": ("compared", 500.0, 2),
            "productivity_mw_per_m3s": ("compared", 0.4, 2),
        }


class TestReferenceMinStorage:
    def test_is_the_floor_the_conversion_operates_over(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cadastro = pd.DataFrame(
            {
                "tipo_regulacao": ["D", "M", "M"],
                "volume_referencia": [120.0, 400.0, 0.0],
                "volume_minimo": [50.0, 80.0, float("nan")],
                "volume_maximo": [500.0, 800.0, 100.0],
            },
            index=[1, 2, 3],
        )
        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.hydro.read_cadastro",
            lambda _case: cadastro,
        )

        floors = _reference_min_storage(cast("NewaveCase", None), [1, 2, 3, 4])

        assert floors == {1: 120.0, 2: 80.0}


class TestCompareMediasSlacks:
    def test_the_slack_totals_count_a_plant_only_newave_has_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nw_hydro = _medias_hydro(
            [(6, "VIOL_POS_EVAP", 2.63), (66, "VIOL_POS_EVAP", 5.26)]
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.readers.read_medias_hydro",
            lambda *_a: nw_hydro,
        )
        hydros = align_by_code(
            "hydro",
            [CodedEntity(6, "FURNAS", 1), CodedEntity(66, "ITAIPU", 1)],
            [CodedEntity(6, "FURNAS", 1)],
        )
        no_bus = _buses({}, {})
        aligned = SystemAlignment(
            hydros, _thermals(), no_bus, align_lines([], [], no_bus)
        )
        with dx.collect():
            medias = _compare_medias(
                tmp_path,
                tmp_path,
                _EntityMetadata({}, {}, {}, {}, {}, {}),
                aligned,
                {},
            )
        slack = "evaporation_violation_pos_m3s"
        novomodelo_hydro = pl.DataFrame(
            {"entity_id": [6], "stage_id": [0], slack: [0.5]}
        )

        per_bus = hydro_slack_per_bus_chart(
            novomodelo_hydro,
            medias.nw_hydro_slacks,
            slack,
            "Evaporation slack by bus",
            None,
            {6: {"bus_ids": [1]}},
            {1: {"name": "SUDESTE"}},
            one_sided=medias.one_sided,
        )
        total = hydro_slack_aggregate_chart(
            novomodelo_hydro, medias.nw_hydro_slacks, slack, "Evaporation slack"
        )

        for html in (per_bus, total):
            traces, _ = plotly_payloads(html)[0]
            drawn = {trace["name"]: trace["y"] for trace in traces}
            assert drawn["NEWAVE"] == [pytest.approx(3.0)]
            assert drawn["Novomodelo Mean"] == [0.5]


def _envelope(*entity_ids: int, variable: str, values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "entity_id": list(entity_ids),
            "stage_id": [0] * len(entity_ids),
            f"{variable}_p10": [value - 1.0 for value in values],
            f"{variable}_p90": [value + 1.0 for value in values],
        }
    )


class TestAggregateBandOfOneSidedPlants:
    """The band sums every plant of the run, so the compared mean has to as
    well: the paired ones and the ones only the case has."""

    @pytest.mark.parametrize("family", ["thermal", "hydro", "bus"])
    def test_the_compared_mean_stays_inside_the_band(self, family: str) -> None:
        entities = align_by_code(
            family,
            [CodedEntity(1, "PAIR"), CodedEntity(2, "DECK ONLY")],
            [CodedEntity(1, "PAIR"), CodedEntity(3, "CASE ONLY")],
        )
        if family == "thermal":
            variable = "generation_mw"
            nw = pl.DataFrame(
                {
                    "newave_code": [1, 2],
                    "stage": [1, 1],
                    "variable": ["GTERMTOT"] * 2,
                    "value": [90.0, 70.0],
                }
            )
            case = pl.DataFrame(
                {"entity_id": [1, 3], "stage_id": [0, 0], variable: [100.0, 50.0]}
            )
            results, one_sided, _ = _compare_thermals(nw, case, entities)
            html = thermal_generation_chart(
                results,
                _envelope(1, 3, variable=variable, values=[100.0, 50.0]),
                one_sided=one_sided,
            )
        elif family == "hydro":
            variable = "generation_mw"
            nw = _medias_hydro([(1, "GHIDUH", 90.0), (2, "GHIDUH", 70.0)])
            case = pl.DataFrame(
                {"entity_id": [1, 3], "stage_id": [0, 0], variable: [100.0, 50.0]}
            )
            results, one_sided, _ = _compare_hydros(nw, case, entities, {}, {})
            html = hydro_aggregate_chart(
                results,
                variable,
                "Hydro Generation (MW)",
                _envelope(1, 3, variable=variable, values=[100.0, 50.0]),
                one_sided=one_sided,
            )
        else:
            variable = "spot_price"
            nw = pl.DataFrame(
                {
                    "newave_code": [1, 2],
                    "stage": [1, 1],
                    "variable": ["CMO"] * 2,
                    "value": [90.0, 70.0],
                }
            )
            case = pl.DataFrame(
                {"entity_id": [1, 3], "stage_id": [0, 0], variable: [100.0, 50.0]}
            )
            net_import = pl.DataFrame(
                schema={
                    "newave_code": pl.Int64,
                    "stage": pl.Int64,
                    "value": pl.Float64,
                }
            )
            results, one_sided, _ = _compare_buses(nw, case, entities, net_import)
            html = system_comparison_chart(
                results,
                variable,
                "Spot Price",
                _envelope(1, 3, variable=variable, values=[100.0, 50.0]),
                one_sided=one_sided,
            )

        traces, _ = plotly_payloads(html)[0]
        drawn = {trace["name"]: trace["y"] for trace in traces}
        assert drawn["Novomodelo Mean"] == [150.0]
        assert drawn["Novomodelo P10"] == [148.0]
        assert drawn["Novomodelo P90"] == [152.0]
        assert drawn["NEWAVE"] == [160.0]

    def test_a_value_newave_lacks_for_a_pair_stays_in_the_compared_mean(
        self,
    ) -> None:
        entities = align_by_code(
            "hydro",
            [CodedEntity(1, "PAIR")],
            [CodedEntity(1, "PAIR"), CodedEntity(3, "CASE ONLY")],
        )
        variable = "generation_mw"
        case = pl.DataFrame(
            {"entity_id": [1, 3], "stage_id": [0, 0], variable: [100.0, 50.0]}
        )
        results, one_sided, unmatched = _compare_hydros(
            _medias_hydro([(1, "QTUR", 7.0)]), case, entities, {}, {}
        )
        dataset = build_results_dataset(
            results,
            PercentileData(
                hydro=_envelope(1, 3, variable=variable, values=[100.0, 50.0])
            ),
            0.05,
            one_sided=one_sided,
            unmatched=unmatched,
        )

        html = report_builder.build_comparison_tabs(dataset)["tab-hydro"]

        traces = next(
            traces
            for traces, layout in plotly_payloads(html)
            if layout["title"]["text"] == "Hydro Generation (MW)"
        )
        drawn = {trace["name"]: trace["y"] for trace in traces}
        assert drawn["Novomodelo Mean"] == [150.0]
        assert drawn["Novomodelo P10"] == [148.0]
        assert "NEWAVE" not in drawn


class TestComputeNwHydroSlacks:
    def test_rows_are_keyed_by_code_in_cubic_metres_per_second(self) -> None:
        nw_hydro = _medias_hydro(
            [
                (6, "VIOL_POS_EVAP", 2.63),
                (66, "VIOL_POS_EVAP", 2.63),
                (99, "VIOL_POS_EVAP", 2.63),
            ]
        )

        slacks = _compute_nw_hydro_slacks(nw_hydro, [6, 66])

        assert slacks["entity_id"].to_list() == [6, 66]
        assert slacks["evaporation_violation_pos_m3s"].to_list() == [1.0, 1.0]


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


def _buses(deck: dict[int, str], case: dict[int, str]) -> Alignment:
    return align_by_code(
        "bus",
        [CodedEntity(code, name) for code, name in deck.items()],
        [CodedEntity(code, name) for code, name in case.items()],
    )


class TestCompareBusesNetImport:
    def test_rows_take_the_medias_stage_offset_and_skip_buses_without_load(
        self,
    ) -> None:
        nw_system = pl.DataFrame(
            {
                "newave_code": [1, 1, 11, 11],
                "stage": [3, 4, 3, 4],
                "variable": ["CMO"] * 4,
                "value": [100.0, 110.0, 0.0, 0.0],
            }
        )
        nw_net_import = pl.DataFrame(
            {
                "newave_code": [1, 1, 11, 11],
                "stage": [3, 4, 3, 4],
                "value": [-200.0, -150.0, 50.0, 40.0],
            }
        )
        novomodelo_bus = pl.DataFrame(
            {
                "entity_id": [1, 1, 11, 11],
                "stage_id": [0, 1, 0, 1],
                "spot_price": [101.0, 111.0, 0.0, 0.0],
                "deficit_mw": [0.0, 0.0, 0.0, 0.0],
                "net_import_mw": [-190.0, -150.0, None, None],
            }
        )

        results, one_sided, _ = _compare_buses(
            nw_system,
            novomodelo_bus,
            _buses({1: "SUDESTE", 11: "NOFICT1"}, {1: "SE", 11: "NOFICT1"}),
            nw_net_import,
        )

        assert one_sided == []
        assert [
            (r.entity_name, r.newave_code, r.novomodelo_id, r.stage, r.newave_value)
            for r in results
            if r.variable == "net_import_mw"
        ] == [("SUDESTE", 1, 1, 0, -200.0), ("SUDESTE", 1, 1, 1, -150.0)]

    def test_a_bus_only_one_side_has_keeps_its_own_values(self) -> None:
        nw_system = pl.DataFrame(
            {
                "newave_code": [1, 11],
                "stage": [3, 3],
                "variable": ["CMO", "CMO"],
                "value": [100.0, 70.0],
            }
        )
        nw_net_import = pl.DataFrame(
            {
                "newave_code": [11, 11],
                "stage": [2, 3],
                "value": [0.0, 50.0],
            }
        )
        novomodelo_bus = pl.DataFrame(
            {
                "entity_id": [1, 12],
                "stage_id": [0, 0],
                "spot_price": [101.0, 80.0],
                "deficit_mw": [None, None],
                "net_import_mw": [None, 5.0],
            },
            schema_overrides={"deficit_mw": pl.Float64},
        )

        results, one_sided, _ = _compare_buses(
            nw_system,
            novomodelo_bus,
            _buses({1: "SUDESTE", 11: "NOFICT1"}, {1: "SE", 12: "NOVA"}),
            nw_net_import,
        )

        assert [
            (r.entity_type, r.entity_name, r.variable, r.newave_value) for r in results
        ] == [("bus", "SUDESTE", "spot_price", 100.0)]
        assert one_sided == [
            SideValue("bus", 11, "NOFICT1", 0, "net_import_mw", "reference", 50.0),
            SideValue("bus", 11, "NOFICT1", 0, "spot_price", "reference", 70.0),
            SideValue("bus", 12, "NOVA", 0, "net_import_mw", "compared", 5.0),
            SideValue("bus", 12, "NOVA", 0, "spot_price", "compared", 80.0),
        ]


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
