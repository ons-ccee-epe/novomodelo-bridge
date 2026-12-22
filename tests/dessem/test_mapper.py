"""Tests for dessem/exporters/fcf/core/mapper.py."""

import itertools
import json
import logging
from dataclasses import replace
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.case_identity import CaseIds, EntityNames, pair_by_name
from novomodelo_bridge.core.errors import StaleRunOutputError
from novomodelo_bridge.core.policy_dates import UNDATED
from novomodelo_bridge.core.tolerances import floats_differ
from novomodelo_bridge.decomp.case_identity import SourceHydro
from novomodelo_bridge.dessem.exporters.fcf.core.cortdeco_writer import (
    storage_coefficients,
)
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
    DAYS_PER_YEAR,
    DECOMP_COST_DIVISOR,
    ENTITY_TYPE_ANTICIPATED_THERMAL,
    ENTITY_TYPE_HYDRO_STORAGE,
    ENTITY_TYPE_HYDRO_TRANSIT_BUCKET,
    EXCLUDED_BUS_ID,
    SUBMARKET_COUNT,
    GnlDeliveries,
    GnlSignal,
    GnlSlot,
    MappingError,
    SourceGnlThermal,
    check_never_active_hydros,
    discount_factors,
    downstream_positions,
    folded_storage_term,
    gnl_block,
    gnl_committed_costs,
    gnl_drop_audit,
    gnl_lag_months,
    gnl_signalled_costs,
    month_after_study_block_hours,
    negate_gnl_array,
    never_active_hydro_ids,
    parse_end_date,
    plant_codes,
    refuse_priced_dropped_buckets,
    second_month_after_study_block_hours,
    select_gnl_deliveries,
    select_submarket_buses,
    storage_plant_ids,
    submarket_for_bus,
    to_decomp_cost,
    to_decomp_costs,
    written_min_storage_hm3,
)
from novomodelo_bridge.dessem.exporters.fcf.core.reader import (
    AffinePieceRecord,
    EntitySlotRecord,
    StageCutPool,
)
from novomodelo_bridge.dessem.exporters.fcf.pipeline import ExportSettings, run_export
from novomodelo_bridge.dessem.exporters.fcf.source import SourceDeck


class TestCostConversion:
    """Test P2: cost division by 1000."""

    def test_to_decomp_cost(self) -> None:
        assert to_decomp_cost(1000.0) == 1.0
        assert to_decomp_cost(0.0) == 0.0
        assert to_decomp_cost(-1000.0) == -1.0

    def test_to_decomp_costs_array(self) -> None:
        values = np.array([1000.0, 2000.0, 3000.0])
        result = to_decomp_costs(values)
        assert list(result) == [1.0, 2.0, 3.0]

    def test_decomp_cost_divisor_constant(self) -> None:
        assert DECOMP_COST_DIVISOR == 1000.0


class TestGnlSignConvention:
    """Test P4: GNL sign negation."""

    def test_negate_gnl_array(self) -> None:
        values = np.array([1.0, -2.0, 0.0])
        result = negate_gnl_array(values)
        assert list(result) == [-1.0, 2.0, 0.0]


class TestSubmarketMapping:
    """Test P6: a bus's submarket is the subsystem code of its deck bus."""

    _POSITION_IDS = pair_by_name(
        EntityNames(buses={1: "SE", 2: "S", 3: "NE", 4: "N", 6: "IV", 11: "FC"}),
        EntityNames(buses={0: "SE", 1: "S", 2: "NE", 3: "N", 4: "FC", 5: "IV"}),
    )

    def test_a_bus_numbered_by_code_is_its_submarket_number(self) -> None:
        assert submarket_for_bus(1, CaseIds()) == 1
        assert submarket_for_bus(4, CaseIds()) == 4
        assert submarket_for_bus(11, CaseIds()) == 11

    def test_a_bus_numbered_by_position_takes_its_deck_code(self) -> None:
        assert submarket_for_bus(0, self._POSITION_IDS) == 1
        assert submarket_for_bus(3, self._POSITION_IDS) == 4
        assert submarket_for_bus(4, self._POSITION_IDS) == 11

    def test_excluded_bus_raises(self) -> None:
        with pytest.raises(MappingError, match="interconnection"):
            submarket_for_bus(EXCLUDED_BUS_ID, CaseIds())
        with pytest.raises(MappingError, match="interconnection"):
            submarket_for_bus(5, self._POSITION_IDS)

    def test_a_bus_id_that_is_no_subsystem_code_raises(self) -> None:
        with pytest.raises(MappingError):
            submarket_for_bus(0, CaseIds())
        with pytest.raises(MappingError):
            submarket_for_bus(-1, CaseIds())
        with pytest.raises(MappingError, match="no submarket of the deck"):
            submarket_for_bus(11, self._POSITION_IDS)

    def test_the_interconnection_bus_is_found_by_name_under_any_id(self) -> None:
        by_position = [
            BusInfo(id=index, name=name)
            for index, name in enumerate(("SE", "S", "NE", "N", "FC", "IV"))
        ]

        selected = select_submarket_buses(by_position)

        assert [bus.name for bus in selected] == ["SE", "S", "NE", "N", "FC"]

    def test_a_case_without_the_interconnection_bus_raises(self) -> None:
        dense = [BusInfo(id=index, name=name) for index, name in enumerate("ABCDEF")]

        with pytest.raises(MappingError, match="exactly one bus named IV"):
            select_submarket_buses(dense)

    def test_select_submarket_buses(self, synthetic_inputs: CaseInputs) -> None:
        selected = select_submarket_buses(synthetic_inputs.buses)
        assert len(selected) == SUBMARKET_COUNT
        assert all(b.id != EXCLUDED_BUS_ID for b in selected)


class TestDiscountFactors:
    """Test P9: discount factors with 365.25 day basis."""

    def test_first_stage_is_one(self, synthetic_inputs: CaseInputs) -> None:
        factors = discount_factors(synthetic_inputs.stages, 0.12)
        assert factors[0] == pytest.approx(1.0)

    def test_factors_are_decreasing(self, synthetic_inputs: CaseInputs) -> None:
        factors = discount_factors(synthetic_inputs.stages, 0.12)
        for i in range(1, len(factors)):
            assert factors[i] < factors[i - 1]

    def test_empty_stages(self) -> None:
        assert discount_factors([], 0.12) == ()

    def test_invalid_rate_raises(self, synthetic_inputs: CaseInputs) -> None:
        with pytest.raises(MappingError, match="exceed -1"):
            discount_factors(synthetic_inputs.stages, -1.0)

    def test_days_per_year_constant(self) -> None:
        assert DAYS_PER_YEAR == 365.25


def _slot(entity_type: int, entity_id: int) -> EntitySlotRecord:
    return EntitySlotRecord(
        entity_type=entity_type,
        entity_id=entity_id,
        subindex=0,
        was_active=True,
        reference_date=UNDATED,
        interval_start=UNDATED,
        interval_end=UNDATED,
    )


def _hydro(hydro_id: int, downstream_id: int | None) -> HydroInfo:
    return HydroInfo(
        id=hydro_id,
        name=f"UHE_{hydro_id}",
        downstream_id=downstream_id,
        min_storage_hm3=0.0,
        max_storage_hm3=1.0,
    )


def _source(*hydro_ids: int) -> dict[int, SourceHydro]:
    return {i: SourceHydro(code=100 + i, name=f"UHE_{i}") for i in hydro_ids}


def _piece(coefficients: list[float], slot_index: int = 0) -> AffinePieceRecord:
    return AffinePieceRecord(
        slot_index=slot_index,
        iteration=slot_index + 1,
        forward_pass_index=0,
        intercept=0.0,
        coefficients=np.array(coefficients),
        is_active=True,
    )


def _never_active(hydro_id: int, downstream_id: int | None = None) -> HydroInfo:
    return replace(_hydro(hydro_id, downstream_id), entry_stage_id=3)


class TestFoldedStorageTerm:
    """Premises P16 and P17: storage valued at a known volume joins the intercept."""

    def test_each_mapped_hydro_adds_its_coefficient_times_its_volume(self) -> None:
        slots = [_slot(ENTITY_TYPE_HYDRO_STORAGE, hydro_id) for hydro_id in (7, 5, 6)]
        piece = _piece([1.0, 2.0, 3.0])

        assert folded_storage_term(piece, slots, {5: 10.0}) == 20.0
        assert folded_storage_term(piece, slots, {5: 10.0, 6: 0.5}) == 21.5
        assert folded_storage_term(piece, slots, {}) == 0.0
        assert (
            folded_storage_term(piece, slots, {7: 20.0, 5: 12.5, 6: 150.0})
            == 1.0 * 20.0 + 2.0 * 12.5 + 3.0 * 150.0
        )

    def test_reads_storage_axes_only(self) -> None:
        slots = [
            _slot(ENTITY_TYPE_HYDRO_STORAGE, 5),
            _slot(ENTITY_TYPE_HYDRO_TRANSIT_BUCKET, 5),
        ]

        assert folded_storage_term(_piece([2.0, 9.0]), slots, {5: 10.0}) == 20.0


class TestWrittenMinStorage:
    """Premise P17: the minimum each written plant's useful volume starts from."""

    def test_a_reservoir_takes_its_minimum_at_the_stage_and_any_other_plant_its_own(
        self,
    ) -> None:
        hydros = [
            replace(_hydro(1, None), min_storage_hm3=40.0),
            replace(_hydro(2, None), min_storage_hm3=150.0),
        ]
        reservoirs = {1: (100.0, 100.0, 40.0)}

        for stage, expected in enumerate((100.0, 100.0, 40.0)):
            assert written_min_storage_hm3(
                hydros, (1, 2), reservoirs, stage, 3, stage_floors_hm3={}
            ) == {1: expected, 2: 150.0}

    def test_a_plant_outside_the_deck_reservoirs_takes_its_pinned_floor(
        self,
    ) -> None:
        hydros = [_hydro(1, None), replace(_hydro(2, None), min_storage_hm3=50.0)]
        reservoirs = {1: (100.0, 100.0, 40.0)}

        for stage, expected in enumerate((100.0, 100.0, 40.0)):
            assert written_min_storage_hm3(
                hydros,
                (1, 2),
                reservoirs,
                stage,
                3,
                stage_floors_hm3={2: {s: 150.0 for s in range(3)}},
            ) == {1: expected, 2: 150.0}

    def test_a_run_of_river_plant_takes_its_floor_at_the_pool_stage(self) -> None:
        hydros = [replace(_hydro(2, None), min_storage_hm3=100.0)]
        floors = {2: {0: 150.0, 2: 160.0}}

        for stage, expected in enumerate((150.0, 100.0, 160.0)):
            assert written_min_storage_hm3(
                hydros, (2,), {}, stage, 3, stage_floors_hm3=floors
            ) == {2: expected}

    def test_a_reservoir_keeps_its_deck_minimum_over_a_pinned_floor(self) -> None:
        hydros = [_hydro(1, None), replace(_hydro(2, None), min_storage_hm3=50.0)]
        reservoirs = {1: (100.0, 100.0, 40.0)}

        for stage, expected in enumerate((100.0, 100.0, 40.0)):
            assert written_min_storage_hm3(
                hydros,
                (1, 2),
                reservoirs,
                stage,
                3,
                stage_floors_hm3={1: {s: 7.0 for s in range(3)}},
            ) == {1: expected, 2: 50.0}

    def test_only_the_written_plants_are_returned(self) -> None:
        hydros = [_hydro(1, None), _hydro(2, None), _hydro(3, None)]

        assert written_min_storage_hm3(
            hydros, (3, 1), {}, 0, 3, stage_floors_hm3={}
        ).keys() == {1, 3}

    @pytest.mark.parametrize("stage", [-1, 3])
    def test_a_stage_outside_the_case_raises(self, stage: int) -> None:
        with pytest.raises(MappingError, match=rf"stage {stage}, which is not one of"):
            written_min_storage_hm3(
                [_hydro(1, None)], (1,), {1: (1.0,) * 3}, stage, 3, stage_floors_hm3={}
            )

    def test_a_deck_with_another_number_of_stages_raises(self) -> None:
        with pytest.raises(
            MappingError, match=r"holds 2 stages but the case holds 3 stages"
        ):
            written_min_storage_hm3(
                [_hydro(1, None)], (1,), {1: (1.0, 2.0)}, 0, 3, stage_floors_hm3={}
            )


class TestNeverActiveHydros:
    """Premise P16: a hydro that never enters the horizon leaves the pair, frozen."""

    def test_hydros_that_enter_at_or_after_the_horizon_end_are_dropped(self) -> None:
        hydros = [
            replace(_hydro(0, None), entry_stage_id=None),
            replace(_hydro(1, None), entry_stage_id=2),
            replace(_hydro(2, None), entry_stage_id=3),
            replace(_hydro(3, None), entry_stage_id=4),
        ]

        assert never_active_hydro_ids(hydros, 3) == {2, 3}

    def test_a_dropped_hydro_outside_the_decks_nw_set_raises(self) -> None:
        hydros = [_hydro(1, None), _never_active(2)]

        with pytest.raises(MappingError, match=r"hydro 2 \(UHE_2, plant 102\)"):
            check_never_active_hydros(
                hydros, _source(1, 2), dormant_codes=(), dropped={2}
            )

    def test_an_nw_hydro_the_case_keeps_active_raises(self) -> None:
        hydros = [_hydro(1, None), _hydro(2, None)]

        with pytest.raises(MappingError, match=r"hydro 2 \(UHE_2, plant 102\)"):
            check_never_active_hydros(
                hydros, _source(1, 2), dormant_codes=(102,), dropped=frozenset()
            )

    def test_a_kept_hydro_draining_into_a_dropped_one_raises(self) -> None:
        hydros = [_hydro(1, 2), _never_active(2)]

        with pytest.raises(
            MappingError, match=r"hydro 1 \(UHE_1, plant 101\).*hydro 2 \(UHE_2"
        ):
            check_never_active_hydros(
                hydros, _source(1, 2), dormant_codes=(102,), dropped={2}
            )

    def test_the_deck_nw_set_with_nothing_draining_into_it_passes(self) -> None:
        hydros = [_hydro(1, None), _never_active(2, downstream_id=1)]

        check_never_active_hydros(
            hydros, _source(1, 2), dormant_codes=(102,), dropped={2}
        )

    def test_a_priced_transit_bucket_on_a_dropped_hydro_raises(self) -> None:
        slots = [
            _slot(ENTITY_TYPE_HYDRO_STORAGE, 1),
            _slot(ENTITY_TYPE_HYDRO_STORAGE, 2),
            _slot(ENTITY_TYPE_HYDRO_TRANSIT_BUCKET, 2),
        ]
        pool = replace(
            _pool(slots, 4),
            pieces=(_piece([1.0, 2.0, 0.0], 0), _piece([1.0, 2.0, 0.5], 1)),
            populated_count=2,
        )

        with pytest.raises(MappingError, match=r"pool 4 .*hydro 2"):
            refuse_priced_dropped_buckets({4: pool}, (4,), {2})

    def test_a_bucket_no_exported_cut_prices_passes(self) -> None:
        slots = [
            _slot(ENTITY_TYPE_HYDRO_STORAGE, 1),
            _slot(ENTITY_TYPE_HYDRO_STORAGE, 2),
            _slot(ENTITY_TYPE_HYDRO_TRANSIT_BUCKET, 2),
        ]
        warm = replace(
            _pool(slots, 0),
            pieces=(_piece([1.0, 2.0, 0.5]),),
            warm_start_count=1,
        )
        zero = replace(_pool(slots, 1), pieces=(_piece([1.0, 2.0, 0.0]),))
        priced = replace(_pool(slots, 2), pieces=(_piece([1.0, 2.0, 0.5]),))
        pools = {0: warm, 1: zero, 2: priced}

        refuse_priced_dropped_buckets(pools, (0, 1), {2})
        refuse_priced_dropped_buckets(pools, (0, 1, 2), {1})

    def test_storage_coefficients_skip_only_the_dropped_axes(self) -> None:
        slots = [_slot(ENTITY_TYPE_HYDRO_STORAGE, hydro_id) for hydro_id in (7, 5, 6)]
        piece = _piece([1.0, 2.0, 3.0])

        assert storage_coefficients(piece, slots, (7, 6), dropped={5}).tolist() == [
            1.0,
            3.0,
        ]
        with pytest.raises(MappingError, match="plant-code record"):
            storage_coefficients(piece, slots, (7,), dropped={5})

    def test_a_dropped_hydro_without_initial_storage_raises(
        self,
        synthetic_case_dir: Path,
        synthetic_source: SourceDeck,
        tmp_path: Path,
    ) -> None:
        hydros_path = synthetic_case_dir / "system" / "hydros.json"
        hydros = json.loads(hydros_path.read_text(encoding="utf-8"))
        hydros["hydros"][2]["entry_stage_id"] = 3
        hydros_path.write_text(json.dumps(hydros), encoding="utf-8")
        output_dir = tmp_path / "dessem_fcf"

        with dx.collect() as diagnostics:
            result = run_export(
                case_dir=synthetic_case_dir,
                source=replace(synthetic_source, dormant_codes=(103,)),
                output_dir=output_dir,
                settings=ExportSettings(),
            )

        assert result == 1
        assert not (output_dir / "mapcut.rv0").exists()
        errors = [d for d in diagnostics if d.code == "dessem-fcf-export-failed"]
        assert len(errors) == 1
        assert "hydro 103 (UHE_C, plant 103)" in errors[0].summary


def _gnl(
    thermal_id: int,
    name: str,
    cost_per_mwh: float = 0.0,
    lead_time_hours: float = 1512.0,
) -> ThermalInfo:
    return ThermalInfo(
        id=thermal_id,
        name=name,
        bus_id=0,
        lead_time_hours=lead_time_hours,
        cost_per_mwh=cost_per_mwh,
    )


class TestGnlLagMonths:
    """Premise P15: each GNL plant's lag months come from the deck's NL record."""

    def test_lags_follow_the_deck_nl_records_whatever_the_lead_time(self) -> None:
        thermals = [_gnl(94, "SANTA CRUZ"), _gnl(95, "PSERGIPE I")]
        source = [
            SourceGnlThermal(code=86, name="SANTA CRUZ", lag_months=2),
            SourceGnlThermal(code=224, name="PSERGIPE I", lag_months=3),
        ]

        assert gnl_lag_months(thermals, source) == (2, 3)

    def test_no_gnl_plants_gives_no_lags(self) -> None:
        assert gnl_lag_months([], []) == ()

    def test_plant_count_mismatch_raises(self) -> None:
        with pytest.raises(
            MappingError, match="declares 0 GNL plants but the case holds 1"
        ):
            gnl_lag_months([_gnl(94, "SANTA CRUZ")], [])

    def test_renamed_plant_raises(self) -> None:
        source = [SourceGnlThermal(code=86, name="OTHER", lag_months=2)]
        with pytest.raises(MappingError, match="'SANTA CRUZ' in the case"):
            gnl_lag_months([_gnl(94, "SANTA CRUZ")], source)

    def test_plant_without_nl_record_raises(self) -> None:
        source = [SourceGnlThermal(code=86, name="SANTA CRUZ", lag_months=None)]
        with pytest.raises(MappingError, match="GNL plant 86 .* has no NL record"):
            gnl_lag_months([_gnl(94, "SANTA CRUZ")], source)


def _delivery_slot(
    thermal_id: int, start: int, end: int, subindex: int = 0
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


def _pool(slots: list[EntitySlotRecord], graph_stage_id: int = 0) -> StageCutPool:
    return StageCutPool(
        stage_id=graph_stage_id,
        node_id=-1,
        graph_stage_id=graph_stage_id,
        state_dimension=len(slots),
        capacity=1,
        warm_start_count=0,
        populated_count=1,
        cost_scale_factor=1.0,
        slots=tuple(slots),
        pieces=(),
    )


def _stage(stage_id: int, start: str, end: str, hours: tuple[float, ...]) -> StageInfo:
    return StageInfo(
        id=stage_id,
        start_date=start,
        end_date=end,
        blocks=tuple(
            BlockInfo(id=i, name=f"B{i}", hours=h) for i, h in enumerate(hours)
        ),
        storage_state=True,
        inflow_lags_state=False,
    )


def _weekly_stages() -> list[StageInfo]:
    return [
        _stage(0, "2026-08-15", "2026-08-22", (24.0, 72.0, 72.0)),
        _stage(1, "2026-08-22", "2026-08-29", (27.0, 68.0, 73.0)),
        _stage(2, "2026-08-29", "2026-09-05", (24.0, 72.0, 72.0)),
    ]


def _storage_slots() -> list[EntitySlotRecord]:
    return [_slot(0, hydro_id) for hydro_id in range(3)]


def _gnl_offsets(n_sbm_gnl: int, n_estagios: int, n_patamares: int) -> CutBlockOffsets:
    return CutBlockOffsets(
        rhs=0,
        pi_varm=1,
        pi_qdefp=2,
        pi_gnl=4,
        ncoef=4 + n_sbm_gnl * n_estagios * n_patamares,
        n_sbm_gnl=n_sbm_gnl,
        n_estagios=n_estagios,
        n_patamares=n_patamares,
    )


# The first stage of `_weekly_stages` starts on 2026-08-15, so a lead of 1512 h
# (63 days) commits there the delivery of the week from 2026-10-17.
_DECIDED_WEEK = (20261017, 20261024)
_NEXT_STAGE_WEEK = (20260822, 20260829)
_FIXED_WEEK = (20261010, 20261017)


def _ring_pool() -> StageCutPool:
    """Three storage slots, then thermal 100's ring with the decided week at subindex 2."""
    return _pool(
        [
            *_storage_slots(),
            _delivery_slot(100, *_NEXT_STAGE_WEEK, subindex=0),
            _delivery_slot(100, 20260829, 20260905, subindex=1),
            _delivery_slot(100, *_DECIDED_WEEK, subindex=2),
        ]
    )


def _slot_of(position: int, start: date, end: date) -> GnlSlot:
    return GnlSlot(position=position, start=start, end=end)


def _week_slot(position: int) -> GnlSlot:
    return _slot_of(position, date(2026, 10, 17), date(2026, 10, 24))


class TestSelectGnlDeliveries:
    """The exported GNL coefficient is the slot of the delivery decided in the first stage.

    That slot is the one whose end, less the plant's lead time, falls in the first
    stage, a boundary going to the earlier stage: the stage novomodelo's lead-time
    resolver names as the deciding one.
    """

    def test_slot_is_found_by_its_delivery_interval_not_by_ring_subindex(self) -> None:
        deliveries = select_gnl_deliveries(
            _ring_pool(), [_gnl(100, "PLANT")], _weekly_stages()
        )

        assert deliveries.slots == (_week_slot(5),)
        assert deliveries.slots[0] is not None
        assert deliveries.slots[0].hours == 168.0

    def test_selection_ignores_ring_order(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, *_DECIDED_WEEK, subindex=0),
                _delivery_slot(100, *_NEXT_STAGE_WEEK, subindex=1),
                _delivery_slot(100, 20260829, 20260905, subindex=2),
            ]
        )

        deliveries = select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

        assert deliveries.slots == (_week_slot(3),)

    def test_a_delivery_commanded_before_the_study_is_never_selected(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, *_NEXT_STAGE_WEEK, subindex=0),
                _delivery_slot(100, 20260829, 20260905, subindex=1),
                _delivery_slot(100, *_FIXED_WEEK, subindex=2),
            ]
        )

        deliveries = select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

        assert deliveries.slots == (None,)

    @pytest.mark.parametrize("noise", [-1e-10, 0.0, 1e-10])
    def test_float_noise_in_the_lead_does_not_move_a_boundary_tie(
        self, noise: float
    ) -> None:
        thermal = _gnl(100, "PLANT", lead_time_hours=1512.0 + noise)
        decided = select_gnl_deliveries(_ring_pool(), [thermal], _weekly_stages())
        fixed = select_gnl_deliveries(
            _pool([*_storage_slots(), _delivery_slot(100, *_FIXED_WEEK)]),
            [thermal],
            _weekly_stages(),
        )

        assert decided.slots == (_week_slot(5),)
        assert fixed.slots == (None,)

    @pytest.mark.parametrize(
        ("lead_time_hours", "found"),
        [
            pytest.param(1512.5, True, id="half-an-hour-longer-still-inside-the-stage"),
            pytest.param(
                1511.5, False, id="half-an-hour-shorter-falls-after-the-stage"
            ),
        ],
    )
    def test_a_lead_that_is_not_a_whole_number_of_days_is_matched_in_hours(
        self, lead_time_hours: float, found: bool
    ) -> None:
        deliveries = select_gnl_deliveries(
            _ring_pool(),
            [_gnl(100, "PLANT", lead_time_hours=lead_time_hours)],
            _weekly_stages(),
        )

        assert deliveries.slots == ((_week_slot(5),) if found else (None,))

    def test_each_plant_is_matched_with_its_own_lead_time_and_interval(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, *_DECIDED_WEEK),
                _delivery_slot(101, 20261003, 20261017),
            ]
        )

        deliveries = select_gnl_deliveries(
            pool,
            [_gnl(100, "A"), _gnl(101, "B", lead_time_hours=1344.0)],
            _weekly_stages(),
        )

        assert deliveries.slots == (
            _week_slot(3),
            _slot_of(4, date(2026, 10, 3), date(2026, 10, 17)),
        )
        assert [slot.hours for slot in deliveries.slots if slot] == [168.0, 336.0]

    def test_slots_follow_the_thermal_order_and_mark_the_missing_one(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(101, *_DECIDED_WEEK),
                _delivery_slot(100, *_NEXT_STAGE_WEEK),
            ]
        )

        deliveries = select_gnl_deliveries(
            pool, [_gnl(100, "A"), _gnl(101, "B")], _weekly_stages()
        )

        assert deliveries.slots == (None, _week_slot(3))

    def test_a_plant_without_a_slot_keeps_the_first_stage(self) -> None:
        deliveries = select_gnl_deliveries(
            _pool(_storage_slots()), [_gnl(100, "PLANT")], _weekly_stages()
        )

        assert deliveries.slots == (None,)
        assert deliveries.first_stage == _weekly_stages()[0]
        assert deliveries.first_stage_hours == 168.0

    def test_two_slots_with_the_same_start_are_refused(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, *_DECIDED_WEEK, subindex=0),
                _delivery_slot(100, *_DECIDED_WEEK, subindex=1),
            ]
        )

        with pytest.raises(
            MappingError,
            match=r"thermal 100 \(PLANT\) has 2 slots decided in the first stage",
        ):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_a_delivery_split_over_several_slots_is_refused(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, 20261017, 20261020, subindex=0),
                _delivery_slot(100, 20261020, 20261024, subindex=1),
            ]
        )

        with pytest.raises(
            MappingError,
            match=r"thermal 100 \(PLANT\) has 2 slots decided in the first stage",
        ):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_a_slot_that_is_not_the_latest_of_the_plant_is_refused(self) -> None:
        pool = _pool(
            [
                *_storage_slots(),
                _delivery_slot(100, *_DECIDED_WEEK, subindex=0),
                _delivery_slot(100, 20261024, 20261031, subindex=1),
            ]
        )

        with pytest.raises(
            StaleRunOutputError,
            match=r"thermal 100 \(PLANT\).*2026-10-24.*later than.*2026-10-17",
        ):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_single_stage_case_with_gnl_is_priced(self) -> None:
        deliveries = select_gnl_deliveries(
            _ring_pool(), [_gnl(100, "PLANT")], _weekly_stages()[:1]
        )

        assert deliveries.slots == (_week_slot(5),)

    def test_first_pool_off_stage_zero_raises(self) -> None:
        pool = _pool([*_storage_slots()], graph_stage_id=1)

        with pytest.raises(MappingError, match="pool is at stage 1"):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_malformed_delivery_start_raises(self) -> None:
        pool = _pool([*_storage_slots(), _delivery_slot(100, 20260230, 20261024)])

        with pytest.raises(
            MappingError, match=r"thermal 100 \(PLANT\).*20260230.*not a YYYYMMDD"
        ):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_undated_delivery_end_raises(self) -> None:
        pool = _pool([*_storage_slots(), _delivery_slot(100, 20261017, UNDATED)])

        with pytest.raises(MappingError, match=r"thermal 100 \(PLANT\).*end .*not a"):
            select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

    def test_undated_slots_are_skipped(self) -> None:
        pool = _pool([*_storage_slots(), _delivery_slot(100, UNDATED, UNDATED)])

        deliveries = select_gnl_deliveries(pool, [_gnl(100, "PLANT")], _weekly_stages())

        assert deliveries.slots == (None,)

    def test_no_gnl_thermal_gives_no_stage(self) -> None:
        deliveries = select_gnl_deliveries(_ring_pool(), [], _weekly_stages())

        assert deliveries == GnlDeliveries(first_stage=None, slots=())
        assert deliveries.first_stage_hours == 0.0

    def test_no_gnl_thermal_is_never_refused(self) -> None:
        pool = _pool(_storage_slots(), graph_stage_id=1)

        deliveries = select_gnl_deliveries(pool, [], _weekly_stages()[:1])

        assert deliveries.first_stage is None


def _deliveries(*slots: GnlSlot | None) -> GnlDeliveries:
    return GnlDeliveries(first_stage=_weekly_stages()[0], slots=slots)


class TestGnlBlock:
    """A GNL coefficient is divided by its own slot's hours, once per entry."""

    def test_weekly_block_holds_each_entry_value_on_every_patamar(self) -> None:
        coefficients = np.array([0.0, 0.0, 0.0, -33600.0, 0.0, -25200.0])

        block = gnl_block(
            _deliveries(_week_slot(3), _week_slot(5)),
            coefficients,
            _gnl_offsets(2, 3, 3),
        )

        assert block.tolist() == [-200.0] * 3 + [0.0] * 6 + [-150.0] * 3 + [0.0] * 6

    def test_each_plant_is_divided_by_the_hours_of_its_own_slot(self) -> None:
        coefficients = np.array([-33600.0, -33600.0])
        longer = _slot_of(1, date(2026, 10, 3), date(2026, 10, 17))

        block = gnl_block(
            _deliveries(_week_slot(0), longer), coefficients, _gnl_offsets(2, 1, 3)
        )

        assert block.tolist() == [-200.0] * 3 + [-100.0] * 3

    def test_a_longer_slot_divides_by_its_interval_hours(self) -> None:
        slot = _slot_of(0, date(2026, 9, 5), date(2026, 10, 1))

        block = gnl_block(
            _deliveries(slot), np.array([-62400.0]), _gnl_offsets(1, 1, 3)
        )

        assert block.tolist() == [-100.0, -100.0, -100.0]

    def test_missing_slot_leaves_its_entry_zero(self) -> None:
        coefficients = np.array([0.0, 0.0, 0.0, -33600.0, 0.0, -25200.0])

        block = gnl_block(
            _deliveries(None, _week_slot(5)), coefficients, _gnl_offsets(2, 3, 3)
        )

        assert block.tolist() == [0.0] * 9 + [-150.0] * 3 + [0.0] * 6

    def test_value_is_the_direct_quotient_not_a_reciprocal_multiply(self) -> None:
        block = gnl_block(
            _deliveries(_week_slot(0)), np.array([-1000.0]), _gnl_offsets(1, 1, 3)
        )

        assert block.tolist() == [-5.9523809523809526] * 3

    def test_no_gnl_entries_give_an_empty_block(self) -> None:
        deliveries = GnlDeliveries(first_stage=None, slots=())

        block = gnl_block(deliveries, np.array([1.0]), _gnl_offsets(0, 3, 3))

        assert block.tolist() == []

    def test_slot_count_that_differs_from_the_layout_raises(self) -> None:
        with pytest.raises(
            MappingError, match="1 GNL delivery slots but .* holds 2 GNL entries"
        ):
            gnl_block(_deliveries(_week_slot(3)), np.zeros(6), _gnl_offsets(2, 3, 3))

    def test_position_past_the_coefficient_vector_raises(self) -> None:
        with pytest.raises(
            MappingError, match="coefficient 6 but the coefficient vector has 6"
        ):
            gnl_block(_deliveries(_week_slot(6)), np.zeros(6), _gnl_offsets(1, 3, 3))

    def test_zero_hour_slot_raises(self) -> None:
        slot = _slot_of(0, date(2026, 10, 17), date(2026, 10, 17))

        with pytest.raises(MappingError, match="0 hours, which cannot convert"):
            gnl_block(_deliveries(slot), np.array([-1.0]), _gnl_offsets(1, 1, 3))


_MAPPER_LOGGER = "novomodelo_bridge.dessem.exporters.fcf.core.mapper"


def _audit_slots() -> list[EntitySlotRecord]:
    """Storage at positions 0-2, then GNL slots 3-6: two thermals, two slots each."""
    return [
        *_storage_slots(),
        _delivery_slot(100, 20260108, 20260115, subindex=0),
        _delivery_slot(100, 20260115, 20260122, subindex=1),
        _delivery_slot(102, 20260115, 20260122, subindex=0),
        _delivery_slot(102, 20260108, 20260115, subindex=2),
    ]


def _audit_pools(
    slots: list[EntitySlotRecord], first_warm_start: int = 0
) -> dict[int, StageCutPool]:
    """Pools 0-2 of five pieces each; *first_warm_start* pieces of pool 0 are warm."""
    pieces = tuple(
        AffinePieceRecord(
            slot_index=k,
            iteration=k + 1,
            forward_pass_index=0,
            intercept=0.0,
            coefficients=np.zeros(len(slots)),
            is_active=True,
        )
        for k in range(5)
    )
    return {
        pool_id: replace(
            _pool(slots, pool_id),
            pieces=pieces,
            populated_count=5,
            warm_start_count=first_warm_start if pool_id == 0 else 0,
        )
        for pool_id in range(3)
    }


def _mapper_messages(
    caplog: pytest.LogCaptureFixture,
) -> list[tuple[str, str]]:
    return [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if record.name == _MAPPER_LOGGER
    ]


def _decomp_like_stages() -> list[StageInfo]:
    """Two June weeks, then the month stage that ends the study on 2026-08-01."""
    return [
        _stage(0, "2026-06-06", "2026-06-13", (15.0, 64.0, 89.0)),
        _stage(1, "2026-06-13", "2026-07-04", (45.0, 192.0, 267.0)),
        _stage(2, "2026-07-04", "2026-08-01", (60.0, 256.0, 356.0)),
    ]


#: The June deck's cortesh.dat shares of June to September 2026.
_JUNE_DECK_FRACTIONS = {
    (2026, 6): (0.0875, 0.3792, 0.5333),
    (2026, 7): (0.0927, 0.3844, 0.5229),
    (2026, 8): (0.0847, 0.3763, 0.539),
    (2026, 9): (0.175, 0.4083, 0.4167),
}


class TestMonthAfterStudyBlockHours:
    """Register 9 splits DECOMP's mean month after the study by cortesh.dat."""

    def test_hours_are_the_mean_month_split_by_the_month_shares(self) -> None:
        hours = month_after_study_block_hours(
            _decomp_like_stages(), _JUNE_DECK_FRACTIONS, 3
        )

        assert hours == tuple(share * 730.5 for share in _JUNE_DECK_FRACTIONS[2026, 8])
        assert hours == pytest.approx((61.87335, 274.88715, 393.7395), abs=1e-12)

    def test_a_study_ending_in_december_takes_january_of_the_next_year(self) -> None:
        stages = [_stage(0, "2026-11-28", "2027-01-01", (100.0, 300.0, 412.0))]
        fractions = {(2026, 12): (0.2, 0.3, 0.5), (2027, 1): (0.25, 0.25, 0.5)}

        hours = month_after_study_block_hours(stages, fractions, 3)

        assert hours == (182.625, 182.625, 365.25)

    def test_a_study_ending_inside_a_month_takes_the_next_whole_month(self) -> None:
        fractions = {(2026, 9): (0.5, 0.25, 0.25), (2026, 10): (0.25, 0.25, 0.5)}

        hours = month_after_study_block_hours(_weekly_stages(), fractions, 3)

        assert hours == (182.625, 182.625, 365.25)

    def test_a_leap_february_takes_the_mean_month_too(self) -> None:
        stages = [_stage(0, "2028-01-29", "2028-02-01", (12.0, 24.0, 36.0))]
        fractions = {(2028, 2): (0.25, 0.25, 0.5)}

        hours = month_after_study_block_hours(stages, fractions, 3)

        assert hours == (182.625, 182.625, 365.25)

    def test_cortesh_without_that_month_is_refused(self) -> None:
        fractions = {
            key: shares
            for key, shares in _JUNE_DECK_FRACTIONS.items()
            if key < (2026, 8)
        }

        with pytest.raises(MappingError) as refused:
            month_after_study_block_hours(_decomp_like_stages(), fractions, 3)

        assert str(refused.value) == (
            "The deck's cortesh.dat gives no patamar durations for 2026-08, the "
            "month after the study, where it covers 2026-06 to 2026-07. Register "
            "9 of mapcut carries that month's load-block hours. This cortesh.dat "
            "is not the one that comes with the NEWAVE cuts the deck's FC NEWV21 "
            "record names, or those cuts do not reach the month. Get the "
            "cortesh.dat that comes with those cuts."
        )

    def test_no_shares_at_all_are_refused(self) -> None:
        with pytest.raises(
            MappingError,
            match=r"no patamar durations for 2026-08, the month after the study\. ",
        ):
            month_after_study_block_hours(_decomp_like_stages(), {}, 3)

    def test_a_different_patamar_count_is_refused(self) -> None:
        with pytest.raises(MappingError) as refused:
            month_after_study_block_hours(
                _decomp_like_stages(), _JUNE_DECK_FRACTIONS, 4
            )

        assert str(refused.value) == (
            "The deck's cortesh.dat gives 3 patamar durations for 2026-08, but the "
            "case's stages have 4 load blocks. This cortesh.dat is not the one "
            "that comes with the NEWAVE cuts the deck's FC NEWV21 record names. "
            "Get the cortesh.dat that comes with those cuts."
        )


class TestSecondMonthAfterStudyBlockHours:
    """The last stage signals the month after the month register 9 carries."""

    def test_hours_are_the_mean_month_split_by_that_months_shares(self) -> None:
        hours = second_month_after_study_block_hours(
            _decomp_like_stages(), _JUNE_DECK_FRACTIONS, 3
        )

        assert hours == tuple(share * 730.5 for share in _JUNE_DECK_FRACTIONS[2026, 9])
        assert hours == pytest.approx((127.8375, 298.26315, 304.39935), abs=1e-12)

    def test_cortesh_without_that_month_is_refused(self) -> None:
        fractions = {
            key: shares
            for key, shares in _JUNE_DECK_FRACTIONS.items()
            if key < (2026, 9)
        }

        with pytest.raises(
            MappingError,
            match=r"no patamar durations for 2026-09, the second month after the "
            r"study, where it covers 2026-06 to 2026-08\. Register 10 of mapcut "
            r"prices the GNL generation the last stage signals for that month\.",
        ):
            second_month_after_study_block_hours(_decomp_like_stages(), fractions, 3)


class TestGnlDropAudit:
    """Premise P14 counts the GNL coefficients the written cuts leave out."""

    def test_only_the_first_pool_writes_its_delivered_positions(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pools = _audit_pools(_audit_slots())

        with caplog.at_level(logging.INFO, logger=_MAPPER_LOGGER):
            audit = gnl_drop_audit(
                pools, (0, 1, 2), _deliveries(_week_slot(3), _week_slot(6))
            )

        assert audit.per_pool == ((0, 10), (1, 20), (2, 20))
        assert audit.total == 50
        assert _mapper_messages(caplog) == [
            (
                "INFO",
                "premise P14 drops 50 anticipated-thermal coefficients: "
                "pool 0=10, pool 1=20, pool 2=20",
            )
        ]

    def test_warm_start_pieces_are_not_written_cuts(self) -> None:
        pools = _audit_pools(_audit_slots(), first_warm_start=2)

        audit = gnl_drop_audit(
            pools, (0, 1, 2), _deliveries(_week_slot(3), _week_slot(6))
        )

        assert audit.per_pool == ((0, 6), (1, 20), (2, 20))

    def test_a_missing_delivery_counts_every_gnl_slot_of_the_first_pool(self) -> None:
        pools = _audit_pools(_audit_slots())

        audit = gnl_drop_audit(pools, (0, 1, 2), _deliveries(None, None))

        assert audit.per_pool == ((0, 20), (1, 20), (2, 20))

    def test_pools_outside_the_trunk_are_not_counted(self) -> None:
        pools = _audit_pools(_audit_slots())

        audit = gnl_drop_audit(pools, (0, 1), _deliveries(_week_slot(3), _week_slot(6)))

        assert audit.per_pool == ((0, 10), (1, 20))
        assert audit.total == 30

    def test_no_trunk_pool_drops_nothing(self) -> None:
        audit = gnl_drop_audit({}, (), GnlDeliveries(first_stage=None, slots=()))

        assert audit.per_pool == ()
        assert audit.total == 0

    def test_pools_without_gnl_slots_log_one_info_and_no_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pools = _audit_pools(_storage_slots())

        with caplog.at_level(logging.INFO, logger=_MAPPER_LOGGER):
            audit = gnl_drop_audit(
                pools,
                (0, 1, 2),
                GnlDeliveries(first_stage=None, slots=()),
            )

        assert audit.total == 0
        assert _mapper_messages(caplog) == [
            (
                "INFO",
                "premise P14 drops no anticipated-thermal coefficients on this case",
            )
        ]


class TestStoragePlantIds:
    """Storage slots give the plant order of every per-plant record."""

    def test_ids_follow_slot_order(self) -> None:
        slots = [_slot(0, 3), _slot(0, 1), _slot(0, 2), _slot(2, 100)]

        assert storage_plant_ids(slots) == (3, 1, 2)

    def test_storage_after_another_axis_raises(self) -> None:
        with pytest.raises(MappingError, match="instead of leading the slots"):
            storage_plant_ids([_slot(2, 100), _slot(0, 1)])


class TestPlantCodes:
    """The plant-code record carries the deck code of each storage axis."""

    def test_codes_follow_plant_order(self) -> None:
        assert plant_codes((2, 0, 1), _source(0, 1, 2)) == (102, 100, 101)

    def test_storage_hydro_missing_from_deck_raises(self) -> None:
        with pytest.raises(
            MappingError, match="storage hydro ids not in the deck: \\[5\\]"
        ):
            plant_codes((0, 5), _source(0, 1))


class TestDownstreamPositions:
    """The mapcut downstream record holds 1-based positions, not plant codes."""

    def test_entries_are_positions_into_the_plant_list(self) -> None:
        # A chain 0 -> 1 -> 2 -> 3, plus a second plant feeding 2.
        hydros = [
            _hydro(0, 1),
            _hydro(1, 2),
            _hydro(2, 3),
            _hydro(3, None),
            _hydro(4, 2),
        ]

        assert downstream_positions(hydros, (0, 1, 2, 3, 4)) == (2, 3, 4, 0, 3)

    def test_entries_follow_plant_order_not_id_order(self) -> None:
        hydros = [_hydro(0, 2), _hydro(1, 0), _hydro(2, None)]

        assert downstream_positions(hydros, (2, 0, 1)) == (0, 1, 2)

    def test_unknown_downstream_hydro_raises(self) -> None:
        with pytest.raises(MappingError, match="names downstream hydro 9"):
            downstream_positions([_hydro(0, 9)], (0,))


def _window(thermal_id: int, start: str, end: str, mw: float) -> CommitmentWindow:
    return CommitmentWindow(
        thermal_id=thermal_id,
        start_date=date.fromisoformat(start),
        end_date=date.fromisoformat(end),
        value_mw=mw,
    )


def _weekly_windows(thermal_id: int, *mw: float) -> list[CommitmentWindow]:
    return [
        _window(thermal_id, stage.start_date, stage.end_date, value)
        for stage, value in zip(_weekly_stages(), mw, strict=True)
    ]


class TestGnlCommittedCosts:
    """Premise P11: the committed GNL cost of each stage, in DECOMP's 10^3 R$."""

    def test_two_plants_with_one_window_per_stage(self) -> None:
        stages = _weekly_stages()
        thermals = [_gnl(100, "GNL_A", 200.0), _gnl(102, "GNL_B", 300.0)]
        windows = [
            _window(100, "2026-08-15", "2026-08-22", 10.0),
            _window(100, "2026-08-22", "2026-08-29", 0.0),
            _window(100, "2026-08-29", "2026-09-05", 0.0),
            _window(102, "2026-08-15", "2026-08-22", 5.0),
            _window(102, "2026-08-22", "2026-08-29", 20.0),
            _window(102, "2026-08-29", "2026-09-05", 0.0),
        ]

        costs = gnl_committed_costs(stages, thermals, windows)

        assert [c.value for c in costs] == [588.0, 1008.0, 0.0]
        assert [c.committed_mw for c in costs] == [
            (10.0, 5.0),
            (0.0, 20.0),
            (0.0, 0.0),
        ]

    def test_each_entry_carries_its_stage_and_its_block_hours(self) -> None:
        stages = _weekly_stages()

        costs = gnl_committed_costs(stages, [], [])

        assert [c.stage for c in costs] == stages
        assert [c.hours for c in costs] == [168.0, 168.0, 168.0]

    def test_a_window_over_two_stages_contributes_to_each(self) -> None:
        windows = [_window(100, "2026-08-15", "2026-08-29", 10.0)]

        costs = gnl_committed_costs(
            _weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows
        )

        assert [c.value for c in costs] == [336.0, 336.0, 0.0]
        assert costs[2].committed_mw[0] is None

    def test_a_window_starting_before_the_study_covers_its_first_stage(self) -> None:
        windows = [_window(100, "2026-08-01", "2026-08-22", 10.0)]

        costs = gnl_committed_costs(
            _weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows
        )

        assert [c.value for c in costs] == [336.0, 0.0, 0.0]

    def test_a_window_ending_on_the_study_start_contributes_nothing(self) -> None:
        windows = [_window(100, "2026-08-01", "2026-08-15", 10.0)]

        costs = gnl_committed_costs(
            _weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows
        )

        assert [c.value for c in costs] == [0.0, 0.0, 0.0]
        assert [c.committed_mw for c in costs] == [(None,), (None,), (None,)]

    def test_a_window_after_the_horizon_contributes_nothing_and_raises_nothing(
        self,
    ) -> None:
        windows = [
            _window(100, "2026-08-15", "2026-08-29", 10.0),
            _window(100, "2026-09-05", "2026-09-12", 10.0),
        ]

        costs = gnl_committed_costs(
            _weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows
        )

        assert [c.value for c in costs] == [336.0, 336.0, 0.0]

    def test_an_uncovered_stage_is_priced_at_zero_and_not_checked_for_hours(
        self,
    ) -> None:
        stages = [
            _stage(0, "2026-08-15", "2026-08-22", (168.0,)),
            _stage(1, "2026-08-22", "2026-08-29", (100.0,)),
        ]
        windows = [_window(100, "2026-08-15", "2026-08-22", 10.0)]

        costs = gnl_committed_costs(stages, [_gnl(100, "GNL_A", 200.0)], windows)

        assert [c.value for c in costs] == [336.0, 0.0]
        assert costs[1].committed_mw == (None,)

    def test_no_gnl_thermal_and_no_window_is_never_refused_on_hours(self) -> None:
        stages = [_stage(0, "2026-08-01", "2026-09-01", (730.0,))]

        costs = gnl_committed_costs(stages, [], [])

        assert [c.value for c in costs] == [0.0]
        assert costs[0].committed_mw == ()

    def test_rv2_values_reproduce_the_decomp_mapcut_record(self) -> None:
        stages = [
            _stage(0, "2026-08-15", "2026-08-22", (168.0,)),
            _stage(1, "2026-08-22", "2026-08-29", (168.0,)),
            _stage(2, "2026-08-29", "2026-09-05", (168.0,)),
            _stage(3, "2026-09-05", "2026-10-01", (624.0,)),
        ]
        thermals = [_gnl(98, "SANTA CRUZ", 181.34), _gnl(99, "PSERGIPE I", 363.06)]
        santa_cruz_mw = (350.0, 350.0, 56.25, 21000 / 624)
        windows = [
            window
            for stage, mw in zip(stages, santa_cruz_mw, strict=True)
            for window in (
                _window(98, stage.start_date, stage.end_date, mw),
                _window(99, stage.start_date, stage.end_date, 0.0),
            )
        ]

        costs = gnl_committed_costs(stages, thermals, windows)

        expected = (10662.792, 10662.792, 1713.663, 3808.14)
        for cost, value in zip(costs, expected, strict=True):
            assert not floats_differ(cost.value, value)

    def test_a_window_covering_a_stage_in_part_raises(self) -> None:
        windows = [_window(100, "2026-08-18", "2026-08-22", 10.0)]

        with pytest.raises(
            MappingError,
            match=r"GNL thermal 100 \(GNL_A\) has a commitment window from "
            r"2026-08-18 to 2026-08-22 that covers stage 0 .* only in part",
        ):
            gnl_committed_costs(_weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows)

    def test_two_half_windows_tiling_a_stage_raise_at_the_first(self) -> None:
        windows = [
            _window(100, "2026-08-15", "2026-08-18", 10.0),
            _window(100, "2026-08-18", "2026-08-22", 10.0),
        ]

        with pytest.raises(
            MappingError, match=r"from 2026-08-15 to 2026-08-18 that covers stage 0"
        ):
            gnl_committed_costs(_weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows)

    def test_block_hours_that_differ_from_the_calendar_span_raise(self) -> None:
        stages = [_stage(0, "2026-08-15", "2026-08-22", (24.0, 72.0, 70.0))]
        windows = [_window(100, "2026-08-15", "2026-08-22", 10.0)]

        with pytest.raises(
            MappingError, match=r"stage 0 .* sum to 166 h against 168 h"
        ):
            gnl_committed_costs(stages, [_gnl(100, "GNL_A", 200.0)], windows)

    def test_a_non_iso_end_date_raises(self) -> None:
        stage = _stage(0, "2026-08-01", "2026-13-01", (744.0,))

        with pytest.raises(
            MappingError, match=r"stage 0 end_date '2026-13-01' is not ISO-8601"
        ):
            parse_end_date(stage)

    def test_no_stage_gives_no_cost(self) -> None:
        assert gnl_committed_costs([], [_gnl(100, "GNL_A", 200.0)], []) == ()

    @pytest.mark.parametrize(
        ("gnl_thermals", "gnl_windows"),
        [
            ((_gnl(100, "GNL_A"),), _weekly_windows(100, 10.0, 0.0, 0.0)),
            ((), []),
        ],
        ids=["with-gnl-thermals", "without-gnl-thermals"],
    )
    def test_a_window_of_a_thermal_that_is_not_gnl_raises(
        self,
        gnl_thermals: tuple[ThermalInfo, ...],
        gnl_windows: list[CommitmentWindow],
    ) -> None:
        windows = [*gnl_windows, _window(101, "2026-08-15", "2026-08-22", 10.0)]

        with pytest.raises(
            MappingError,
            match=r"from 2026-08-15 to 2026-08-22 names thermal 101, "
            r"which is not a GNL thermal",
        ):
            gnl_committed_costs(_weekly_stages(), gnl_thermals, windows)

    @pytest.mark.parametrize(
        ("windows", "missing"),
        [
            (_weekly_windows(100, 10.0, 0.0, 0.0), r"102 \(GNL_B\)"),
            ([], r"100 \(GNL_A\)"),
        ],
        ids=["other-thermal-has-windows", "no-windows-at-all"],
    )
    def test_a_gnl_thermal_without_a_window_raises(
        self, windows: list[CommitmentWindow], missing: str
    ) -> None:
        thermals = [_gnl(100, "GNL_A"), _gnl(102, "GNL_B")]

        with pytest.raises(
            MappingError,
            match=rf"GNL thermal {missing} has no commitment window in the case's "
            r"commitment windows \(`thermals\[\]\.commitments` of "
            r"boundary_conditions\.json, or `past_anticipated_commitments` of the "
            r"deprecated initial_conditions\.json\)",
        ):
            gnl_committed_costs(_weekly_stages(), thermals, windows)

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (
                ("2026-08-29", "2026-09-12"),
                r"from 2026-08-29 to 2026-09-12 that runs past the study's end "
                r"2026-09-05",
            ),
            (
                ("2026-08-15", "2026-08-29"),
                r"GNL thermal 100 \(GNL_A\) has 2 commitment windows covering stage 0",
            ),
        ],
        ids=["straddle", "overlap"],
    )
    def test_a_window_position_a_solved_case_cannot_hold_raises(
        self, extra: tuple[str, str], message: str
    ) -> None:
        windows = [*_weekly_windows(100, 10.0, 0.0, 0.0), _window(100, *extra, 50.0)]

        with pytest.raises(MappingError, match=message):
            gnl_committed_costs(_weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows)

    @pytest.mark.parametrize(
        "extra",
        [("2026-09-05", "2026-09-12"), ("2026-08-08", "2026-08-15")],
        ids=["post-horizon", "pre-study"],
    )
    def test_a_window_with_no_coverage_on_any_stage_is_allowed(
        self, extra: tuple[str, str]
    ) -> None:
        windows = [*_weekly_windows(100, 10.0, 0.0, 0.0), _window(100, *extra, 50.0)]

        costs = gnl_committed_costs(
            _weekly_stages(), [_gnl(100, "GNL_A", 200.0)], windows
        )

        assert [c.value for c in costs] == [336.0, 0.0, 0.0]
        assert [c.committed_mw for c in costs] == [(10.0,), (0.0,), (0.0,)]

    def test_no_gnl_thermal_and_no_window_prices_every_stage_at_zero(self) -> None:
        costs = gnl_committed_costs(_weekly_stages(), (), ())

        assert [c.value for c in costs] == [0.0, 0.0, 0.0]


def _june_like_stages() -> list[StageInfo]:
    """Four June weeks, then the July month stage that ends the study on 2026-08-01."""
    weeks = ("2026-06-06", "2026-06-13", "2026-06-20", "2026-06-27", "2026-07-04")
    return [
        *(
            _stage(k, start, end, (15.0, 64.0, 89.0))
            for k, (start, end) in enumerate(itertools.pairwise(weeks))
        ),
        _stage(4, "2026-07-04", "2026-08-01", (60.0, 256.0, 356.0)),
    ]


_AUGUST_HOURS = (63.0168, 279.9672, 401.016)
_SEPTEMBER_HOURS = (126.0, 293.976, 300.024)
_AUGUST_DELIVERIES = frozenset(date(2026, 8, day) for day in (8, 15, 22, 29)) | {
    date(2026, 9, 5)
}


def _june_signals(mw_a: float = 350.0, mw_b: float = 0.0) -> list[GnlSignal]:
    return [
        GnlSignal(100, mw_a, _AUGUST_DELIVERIES),
        GnlSignal(102, mw_b, _AUGUST_DELIVERIES),
    ]


def _june_thermals() -> list[ThermalInfo]:
    return [_gnl(100, "GNL_A", 168.79), _gnl(102, "GNL_B", 496.34)]


def _june_windows() -> list[CommitmentWindow]:
    return [
        _window(thermal_id, "2026-08-01", "2026-08-08", mw)
        for thermal_id, mw in ((100, 350.0), (102, 0.0))
    ]


class TestGnlSignalledCosts:
    """Premise P25: the GNL generation the first and last stages signal past the study."""

    def test_first_and_last_stages_price_the_signal_and_the_rest_hold_zero(
        self,
    ) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            _june_signals(),
            _june_windows(),
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.12,
        )

        august = 350.0 * 744.0 * 168.79 / 1000 * 1.12 ** (-56 / DAYS_PER_YEAR)
        september = 350.0 * 720.0 * 168.79 / 1000 * 1.12 ** (-28 / DAYS_PER_YEAR)
        assert [c.value for c in costs] == pytest.approx(
            [august * 4 / 5, 0.0, 0.0, 0.0, september], rel=1e-12
        )
        assert [c.month_start for c in costs] == [
            date(2026, 8, 1),
            None,
            None,
            None,
            date(2026, 9, 1),
        ]
        assert [c.hours for c in costs] == pytest.approx([744.0, 0, 0, 0, 720.0])

    def test_the_first_stage_prices_the_deliveries_not_committed_before_the_study(
        self,
    ) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            _june_signals(),
            _june_windows(),
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.12,
        )

        assert costs[0].shares == (Fraction(4, 5), Fraction(4, 5))
        assert costs[-1].shares == (Fraction(1), Fraction(1))

    def test_a_month_without_a_committed_delivery_is_priced_whole(self) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            _june_signals(),
            [],
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.0,
        )

        assert costs[0].shares == (Fraction(1), Fraction(1))
        assert costs[0].value == pytest.approx(350.0 * 744.0 * 168.79 / 1000)

    def test_a_month_without_any_delivery_is_priced_at_zero(self) -> None:
        signals = [GnlSignal(100, 350.0, frozenset()), GnlSignal(102, 0.0, frozenset())]

        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            signals,
            [],
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.12,
        )

        assert costs[0].shares == (Fraction(0), Fraction(0))
        assert costs[0].value == 0.0

    def test_the_first_stage_is_discounted_to_the_months_first_day(self) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            _june_signals(),
            _june_windows(),
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.12,
        )

        assert costs[0].discount == pytest.approx(1.12 ** (-56 / DAYS_PER_YEAR))
        assert costs[-1].discount == discount_factors(_june_like_stages(), 0.12)[-1]

    def test_each_plant_is_priced_at_its_own_cost(self) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            _june_thermals(),
            _june_signals(mw_a=0.0, mw_b=100.0),
            [],
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.0,
        )

        assert costs[-1].value == pytest.approx(100.0 * 720.0 * 496.34 / 1000)

    def test_a_single_stage_signals_only_the_month_after_the_study(self) -> None:
        stages = [_stage(0, "2026-07-04", "2026-08-01", (60.0, 256.0, 356.0))]

        costs = gnl_signalled_costs(
            stages,
            _june_thermals(),
            _june_signals(),
            _june_windows(),
            _AUGUST_HOURS,
            (),
            0.0,
        )

        assert [c.value for c in costs] == pytest.approx(
            [350.0 * 744.0 * 168.79 / 1000 * 4 / 5]
        )

    @pytest.mark.parametrize(
        "thermals",
        [pytest.param(_june_thermals(), id="with-gnl"), pytest.param([], id="no-gnl")],
    )
    def test_no_signal_gives_zero_on_every_stage(
        self, thermals: list[ThermalInfo]
    ) -> None:
        costs = gnl_signalled_costs(
            _june_like_stages(),
            thermals,
            None if thermals else [],
            _june_windows(),
            _AUGUST_HOURS,
            _SEPTEMBER_HOURS,
            0.12,
        )

        assert [c.value for c in costs] == [0.0] * 5
        assert {c.month_start for c in costs} == {None}

    def test_signals_out_of_the_thermals_order_raise(self) -> None:
        with pytest.raises(ValueError, match=r"name thermals \[102, 100\]"):
            gnl_signalled_costs(
                _june_like_stages(),
                _june_thermals(),
                list(reversed(_june_signals())),
                [],
                _AUGUST_HOURS,
                _SEPTEMBER_HOURS,
                0.12,
            )
