"""Unit tests for novomodelo_bridge.core.emission_checks.

Each rule gets a positive test (synthetic violation caught) and a negative
test (the legal shape passes), run against hand-built artifacts — this module
never imports either pipeline, matching emission_checks.py's own contract.
"""

from __future__ import annotations

import logging

import pyarrow as pa
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.emission_checks import (
    BoundFamily,
    BoundLabels,
    check_block_id_not_on_anticipated_thermal,
    check_bound_block_id_range,
    check_bound_row_uniqueness,
    check_bus_deficit_curves,
    check_diversion_has_channel,
    check_group_bound_envelope,
    check_hydro_bounds_no_raising,
    check_unit_group_envelope,
    clamp_hydro_bounds_to_declared,
    run_and_gate,
)
from novomodelo_bridge.core.errors import EmissionCheckError, FieldParseError
from novomodelo_bridge.core.tolerances import WRITTEN_PRECISION_TOLERANCE

_LOG = logging.getLogger(__name__)


def _hydros(*entries: dict) -> dict:
    return {"hydros": list(entries)}


def _hydro(
    hydro_id: int,
    *,
    max_turbined_m3s: float,
    max_generation_mw: float,
    groups: list[tuple[float, float]] | None = None,
) -> dict:
    """One ``hydros.json`` entry with a declared envelope and unit groups.

    ``groups`` is a list of ``(max_turbined_m3s, max_generation_mw)`` pairs;
    defaults to a single mirror group matching the plant's own declaration
    (holds rule 41 by construction, as ``build_mirror_unit_group`` does).
    """
    if groups is None:
        groups = [(max_turbined_m3s, max_generation_mw)]
    return {
        "id": hydro_id,
        "name": f"Hydro {hydro_id}",
        "generation": {
            "max_turbined_m3s": max_turbined_m3s,
            "max_generation_mw": max_generation_mw,
        },
        "unit_groups": [
            {
                "id": i,
                "max_turbined_m3s": turbined,
                "max_generation_mw": generation,
            }
            for i, (turbined, generation) in enumerate(groups)
        ],
    }


def _thermals(*entries: dict) -> dict:
    return {"thermals": list(entries)}


def _thermal(thermal_id: int, *, anticipated: bool = False) -> dict:
    """One ``thermals.json`` entry, optionally declaring ``anticipated_config``."""
    return {
        "id": thermal_id,
        "name": f"Thermal {thermal_id}",
        "anticipated_config": {"lead_stages": 1} if anticipated else None,
    }


def _stages(*block_counts: int) -> dict:
    return {
        "stages": [
            {"id": i, "blocks": [{"id": b} for b in range(count)]}
            for i, count in enumerate(block_counts)
        ]
    }


def _deficit_rows(
    *rows: tuple[int, int, int | None, int, float | None],
) -> pa.Table:
    """The deficit override table over ``(bus, stage, block, segment, depth)`` rows."""
    columns = list(zip(*rows, strict=True))
    return pa.table(
        {
            "bus_id": pa.array(columns[0], type=pa.int32()),
            "stage_id": pa.array(columns[1], type=pa.int32()),
            "block_id": pa.array(columns[2], type=pa.int32()),
            "segment_index": pa.array(columns[3], type=pa.int32()),
            "depth_mw": pa.array(columns[4], type=pa.float64()),
        }
    )


def _deficit_family(
    *rows: tuple[int, int, int | None, int, float | None],
) -> BoundFamily:
    """The ``Bus deficit`` family over ``(bus, stage, block, segment, depth)`` rows."""
    return BoundFamily(
        "Bus deficit",
        "bus_id",
        _deficit_rows(*rows),
        group_column="segment_index",
        key_only=True,
    )


# ---------------------------------------------------------------------------
# Rule 43 — check_hydro_bounds_no_raising
# ---------------------------------------------------------------------------


class TestHydroBoundsNoRaising:
    def test_hydro_bounds_none_is_not_applicable(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, None)

        assert len(collected) == 1
        assert collected[0].code == "hydro-bounds-raising-not-applicable"
        assert collected[0].severity is Severity.INFO

    def test_table_without_guarded_columns_is_not_applicable(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "min_outflow_m3s": pa.array([5.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, hydro_bounds)

        assert len(collected) == 1
        assert collected[0].code == "hydro-bounds-raising-not-applicable"
        assert collected[0].severity is Severity.INFO
        assert not any(d.severity is Severity.ERROR for d in collected)

    def test_row_raising_declared_turbined_cap_is_caught(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([3], type=pa.int32()),
                "max_turbined_m3s": pa.array([150.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, hydro_bounds)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        diag = errors[0]
        assert diag.code == "hydro-bounds-raises-declared-capacity"
        assert diag.table is not None
        row = diag.table.rows[0]
        # entity, column, stage, declared, offending — all named.
        assert row[0] == 0
        assert row[1] == "max_turbined_m3s"
        assert isinstance(row[2], str) and "3" in row[2]
        assert row[3] == 100.0
        assert row[4] == 150.0

    def test_row_at_or_below_declared_cap_passes(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "max_turbined_m3s": pa.array([100.0, 80.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, hydro_bounds)

        assert collected == []

    def test_generation_column_checked_independently_of_turbined(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_turbined_m3s": pa.array([90.0], type=pa.float64()),
                "max_generation_mw": pa.array([75.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, hydro_bounds)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        assert errors[0].table is not None
        assert [row[1] for row in errors[0].table.rows] == ["max_generation_mw"]


# ---------------------------------------------------------------------------
# Rule 43 repair — clamp_hydro_bounds_to_declared
# ---------------------------------------------------------------------------


def _hydro_with_envelope(
    hydro_id: int,
    *,
    turbined: tuple[float, float] | None = None,
    generation: tuple[float, float] | None = None,
    outflow: tuple[float, float | None] | None = None,
    storage: tuple[float, float] | None = None,
) -> dict:
    """A ``hydros.json`` entry declaring ``(min, max)`` for any of the clampable
    variables — ``generation.min/max_turbined_m3s``, ``generation.min/max_
    generation_mw``, ``outflow.min/max_outflow_m3s`` (max may be ``None``),
    ``reservoir.min/max_storage_hm3``."""
    entry: dict = {"id": hydro_id, "name": f"Hydro {hydro_id}"}
    gen: dict[str, float] = {}
    if turbined is not None:
        gen["min_turbined_m3s"], gen["max_turbined_m3s"] = turbined
    if generation is not None:
        gen["min_generation_mw"], gen["max_generation_mw"] = generation
    if gen:
        entry["generation"] = gen
    if outflow is not None:
        entry["outflow"] = {
            "min_outflow_m3s": outflow[0],
            "max_outflow_m3s": outflow[1],
        }
    if storage is not None:
        entry["reservoir"] = {
            "min_storage_hm3": storage[0],
            "max_storage_hm3": storage[1],
        }
    return entry


#: Source-deck code per hydro id in the clamp tests.
_CODES = {0: 6, 1: 11, 4: 24, 7: 58}


class TestClampHydroBoundsToDeclared:
    """``clamp_hydro_bounds_to_declared`` holds each per-stage limit to the
    plant's declared envelope, so novomodelo rule 43 holds without raising the
    declaration to fit a per-stage override. A cap at the declared max is a
    note; a raise to the stage's floor, where the source model raises one,
    loosens the deck's limit and is a warning; a floor above the capacity is
    written as the deck has it, with a warning."""

    def test_turbined_above_declared_max_is_capped_with_a_note(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                # stage 0 raises above declared (TURBMAXT-style), stage 1 is fine.
                "max_turbined_m3s": pa.array([150.0, 80.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        # The raised value is clamped to the declaration; the in-envelope one is
        # untouched.
        assert result is not None
        assert result["max_turbined_m3s"].to_pylist() == [100.0, 80.0]

        assert len(collected) == 1
        diag = collected[0]
        assert diag.code == "hydro-bounds-clamped-to-declared-capacity"
        assert diag.severity is Severity.INFO
        assert diag.table is not None
        assert diag.table.columns == [
            "Code",
            "Name",
            "Limit",
            "Stages",
            "Deck value",
            "Capacity",
        ]
        assert diag.table.rows == [
            [6, "Hydro 0", "Max turbined flow (m³/s)", "0", 150.0, 100.0]
        ]

        # The clamped table passes the rule-43 error check.
        with dx.collect() as after:
            check_hydro_bounds_no_raising(hydros, result)
        assert not any(d.severity is Severity.ERROR for d in after)

    def test_outflow_vazmaxt_above_declared_max_is_clamped(self) -> None:
        hydros = _hydros(_hydro_with_envelope(7, outflow=(50.0, 500.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([7], type=pa.int32()),
                "stage_id": pa.array([2], type=pa.int32()),
                "max_outflow_m3s": pa.array([600.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_outflow_m3s"].to_pylist() == [500.0]
        assert [(d.code, d.severity) for d in collected] == [
            ("hydro-bounds-clamped-to-declared-capacity", Severity.INFO)
        ]

    def test_storage_above_the_reservoir_is_capped_with_a_note(self) -> None:
        # novomodelo takes a stage's storage ceiling as written, so one above
        # the reservoir would let the plant store more than it holds.
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([2, 3], type=pa.int32()),
                "min_storage_hm3": pa.array([81.5, 81.5], type=pa.float64()),
                "max_storage_hm3": pa.array([448.68, 400.0], type=pa.float64()),
            }
        )
        labels: BoundLabels = {(0, 2, None, "max_storage_hm3"): [("HV 73", 448.68)]}

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=False,
                labels=labels,
            )

        assert result is not None
        assert result["max_storage_hm3"].to_pylist() == [445.35, 400.0]
        assert result["min_storage_hm3"].to_pylist() == [81.5, 81.5]
        (diag,) = collected
        assert diag.code == "hydro-bounds-clamped-to-declared-capacity"
        assert diag.severity is Severity.INFO
        assert diag.table is not None
        assert diag.table.rows == [
            [6, "Hydro 0", "Max storage (hm³)", "HV 73", "2", 448.68, 445.35]
        ]

    def test_storage_floor_above_the_reservoir_stops_the_conversion(self) -> None:
        # novomodelo holds a plant's storage at or above the stage floor as a
        # bound, never priced, so this stage would have no solution.
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([1], type=pa.int32()),
                "min_storage_hm3": pa.array([460.0], type=pa.float64()),
            }
        )
        labels: BoundLabels = {(0, 1, None, "min_storage_hm3"): [("RHV 9", 460.0)]}

        with pytest.raises(
            FieldParseError, match=r"Hydro 0.*stage 2.*460\.0 hm³.*445\.35 hm³"
        ) as raised:
            clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=False,
                labels=labels,
                deck_file="dadger.rv0",
            )

        assert raised.value.path == "dadger.rv0"
        assert raised.value.field == "RHV 9"

    def test_storage_floor_within_written_precision_of_the_reservoir_is_lowered(
        self,
    ) -> None:
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([1], type=pa.int32()),
                "min_storage_hm3": pa.array([445.35 * (1 + 1e-7)], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=False
            )

        assert result is not None
        assert result["min_storage_hm3"].to_pylist() == [445.35]
        assert collected == []

    def test_storage_floor_below_the_plant_minimum_is_raised_with_a_note(self) -> None:
        # The storage cannot fall below the plant's minimum, so the raise
        # cannot bind.
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "min_storage_hm3": pa.array([4.0, 20.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=False
            )

        assert result is not None
        assert result["min_storage_hm3"].to_pylist() == [10.0, 20.0]
        (diag,) = collected
        assert diag.code == "hydro-bounds-storage-floor-below-minimum"
        assert diag.severity is Severity.INFO
        assert diag.table is not None
        assert diag.table.rows == [[6, "Hydro 0", "Min storage (hm³)", "0", 4.0, 10.0]]

    @pytest.mark.parametrize(
        ("min_storage", "max_storage"),
        [(None, 5.0), (81.5, 50.0)],
        ids=["below-the-plant-minimum", "below-the-stage-floor"],
    )
    def test_storage_ceiling_below_the_floor_stops_the_conversion(
        self, min_storage: float | None, max_storage: float
    ) -> None:
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([3], type=pa.int32()),
                "min_storage_hm3": pa.array([min_storage], type=pa.float64()),
                "max_storage_hm3": pa.array([max_storage], type=pa.float64()),
            }
        )

        with pytest.raises(FieldParseError, match=r"Hydro 0.*stage 4"):
            clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=False
            )

    def test_storage_ceiling_below_the_floor_is_raised_on_raise_to_minimum(
        self,
    ) -> None:
        hydros = _hydros(_hydro_with_envelope(0, storage=(10.0, 445.35)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([3], type=pa.int32()),
                "min_storage_hm3": pa.array([81.5], type=pa.float64()),
                "max_storage_hm3": pa.array([50.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_storage_hm3"].to_pylist() == [81.5]
        (diag,) = collected
        assert diag.code == "hydro-bounds-raised-to-declared-minimum"

    def test_null_declared_max_leaves_bound_untouched(self) -> None:
        # Run-of-river plant: no outflow ceiling declared -> nothing to clamp.
        hydros = _hydros(_hydro_with_envelope(1, outflow=(131.0, None)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([1], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_outflow_m3s": pa.array([9999.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is hydro_bounds  # unchanged object
        assert collected == []

    def test_value_below_declared_min_is_raised_with_a_warning(self) -> None:
        # A MAX bound driven below the plant's own floor (max < min is
        # infeasible) is raised to the declared min — the "floor" half.
        hydros = _hydros(_hydro_with_envelope(4, outflow=(131.0, 800.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([4], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_outflow_m3s": pa.array([100.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_outflow_m3s"].to_pylist() == [131.0]
        assert len(collected) == 1
        diag = collected[0]
        assert diag.code == "hydro-bounds-raised-to-declared-minimum"
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.rows == [
            [24, "Hydro 4", "Max outflow (m³/s)", "0", 100.0, 131.0]
        ]

    def test_within_envelope_is_untouched(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_turbined_m3s": pa.array([100.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is hydro_bounds
        assert collected == []

    def test_none_table_returns_none(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        assert (
            clamp_hydro_bounds_to_declared(
                hydros, None, source_codes=_CODES, raise_to_minimum=True
            )
            is None
        )

    @pytest.mark.parametrize(
        ("ceiling_factor", "notes"),
        [
            (1 + WRITTEN_PRECISION_TOLERANCE / 2, 0),
            (1 + 2 * WRITTEN_PRECISION_TOLERANCE, 1),
        ],
    )
    def test_cap_is_reported_only_past_the_written_precision(
        self, ceiling_factor: float, notes: int
    ) -> None:
        hydros = _hydros(_hydro_with_envelope(0, generation=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array(
                    [100.0 * ceiling_factor], type=pa.float64()
                ),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_generation_mw"].to_pylist() == [100.0]
        assert [d.code for d in collected] == [
            "hydro-bounds-clamped-to-declared-capacity"
        ] * notes

    @pytest.mark.parametrize(
        "unit_power",
        [611.111, 611.1110229492188],
        ids=["decimal", "float32"],
    )
    def test_belo_monte_re_ceiling_is_capped_silently(self, unit_power: float) -> None:
        # BELO MONTE's 18 units of 611.111 MW (hidr.dat stores the float32)
        # against the 11000 MW its RE ceiling writes.
        capacity = 18 * unit_power
        hydros = _hydros(_hydro_with_envelope(0, generation=(0.0, capacity)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array([11000.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_generation_mw"].to_pylist() == [capacity]
        assert collected == []

    def test_raise_within_written_precision_is_silent(self) -> None:
        hydros = _hydros(_hydro_with_envelope(4, outflow=(131.0, 800.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([4], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_outflow_m3s": pa.array([130.9999], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_outflow_m3s"].to_pylist() == [131.0]
        assert collected == []

    def test_labels_name_the_constraints_above_the_capacity(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, generation=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "block_id": pa.array([0, 1], type=pa.int32()),
                "max_generation_mw": pa.array([150.0, 120.0], type=pa.float64()),
            }
        )
        labels: BoundLabels = {
            (0, 0, 0, "max_generation_mw"): [("RE 654", 150.0)],
            # RE 656 sits below the capacity and is not the one capped.
            (0, 0, 1, "max_generation_mw"): [("RE 655", 120.0), ("RE 656", 90.0)],
            (0, 0, None, "max_generation_mw"): [("RE 657", 200.0)],
        }

        with dx.collect() as collected:
            clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=True,
                labels=labels,
            )

        (diag,) = collected
        assert diag.code == "hydro-bounds-clamped-to-declared-capacity"
        assert diag.table is not None
        assert diag.table.columns == [
            "Code",
            "Name",
            "Limit",
            "Set by",
            "Stages",
            "Deck value",
            "Capacity",
        ]
        assert diag.table.rows == [
            [
                6,
                "Hydro 0",
                "Max generation (MW)",
                "RE 654, RE 657, RE 655",
                "0",
                150.0,
                100.0,
            ]
        ]

    def test_raise_targets_the_stage_floor(self) -> None:
        # Stage 0 sets a 120 floor above the 90 ceiling: the ceiling rises to
        # the floor, though the plant's own minimum is 0. Stage 1's 80 floor
        # is below the plant's 131 minimum: its 90 ceiling meets the stage's
        # floor and stays.
        hydros = _hydros(_hydro_with_envelope(4, outflow=(131.0, 800.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([4, 4], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "min_outflow_m3s": pa.array([200.0, 80.0], type=pa.float64()),
                "max_outflow_m3s": pa.array([90.0, 90.0], type=pa.float64()),
            }
        )
        labels: BoundLabels = {
            (4, 0, None, "min_outflow_m3s"): [("RQ", 200.0)],
            (4, 0, None, "max_outflow_m3s"): [("RHQ 12", 90.0)],
        }

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=True,
                labels=labels,
            )

        assert result is not None
        assert result["min_outflow_m3s"].to_pylist() == [200.0, 80.0]
        assert result["max_outflow_m3s"].to_pylist() == [200.0, 90.0]
        (diag,) = collected
        assert diag.code == "hydro-bounds-raised-to-declared-minimum"
        assert diag.severity is Severity.WARNING
        assert diag.table is not None
        assert diag.table.columns[-2:] == ["Deck value", "Raised to"]
        assert diag.table.rows == [
            [24, "Hydro 4", "Max outflow (m³/s)", "RHQ 12, RQ", "0", 90.0, 200.0]
        ]

    def test_raise_stops_at_the_capacity(self) -> None:
        # A 150 floor over a 100 capacity raises the 50 ceiling only to 100;
        # the floor is then above the capacity and reported on its own.
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([3], type=pa.int32()),
                "min_turbined_m3s": pa.array([150.0], type=pa.float64()),
                "max_turbined_m3s": pa.array([50.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["max_turbined_m3s"].to_pylist() == [100.0]
        assert result["min_turbined_m3s"].to_pylist() == [150.0]
        assert [(d.code, d.severity) for d in collected] == [
            ("hydro-bounds-raised-to-declared-minimum", Severity.WARNING),
            ("hydro-bounds-floor-above-declared-capacity", Severity.WARNING),
        ]

    def test_without_the_raise_a_ceiling_below_the_floor_is_kept(self) -> None:
        # A source model that violates whichever soft limit is cheaper keeps
        # stage 0's 90 ceiling under its 200 floor and stage 1's 100 ceiling
        # under the plant's 131 minimum; its caller reports the pair.
        hydros = _hydros(_hydro_with_envelope(4, outflow=(131.0, 800.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([4, 4], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "min_outflow_m3s": pa.array([200.0, None], type=pa.float64()),
                "max_outflow_m3s": pa.array([90.0, 100.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=False
            )

        assert result is hydro_bounds
        assert collected == []

    def test_without_the_raise_a_floor_above_the_capacity_is_reported(
        self,
    ) -> None:
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([3], type=pa.int32()),
                "min_turbined_m3s": pa.array([150.0], type=pa.float64()),
                "max_turbined_m3s": pa.array([50.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=False
            )

        assert result is hydro_bounds
        (floor,) = collected
        assert floor.code == "hydro-bounds-floor-above-declared-capacity"
        assert floor.table is not None
        assert floor.table.rows == [
            [6, "Hydro 0", "Min turbined flow (m³/s)", "3", 150.0, 100.0]
        ]

    def test_a_floor_the_caller_reported_is_not_reported_again(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, turbined=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([3, 4], type=pa.int32()),
                "min_turbined_m3s": pa.array([150.0, 140.0], type=pa.float64()),
                "max_turbined_m3s": pa.array([50.0, 50.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=False,
                reported_floors={(0, 3, None, "min_turbined_m3s")},
            )

        assert result is hydro_bounds
        (floor,) = collected
        assert floor.code == "hydro-bounds-floor-above-declared-capacity"
        assert floor.table is not None
        assert floor.table.rows == [
            [6, "Hydro 0", "Min turbined flow (m³/s)", "4", 140.0, 100.0]
        ]

    def test_floor_above_capacity_is_written_with_a_warning(self) -> None:
        # The ceiling is capped at 100; the 120 floor beside it stays.
        hydros = _hydros(_hydro_with_envelope(0, generation=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([2], type=pa.int32()),
                "min_generation_mw": pa.array([120.0], type=pa.float64()),
                "max_generation_mw": pa.array([130.0], type=pa.float64()),
            }
        )
        labels: BoundLabels = {
            (0, 2, None, "min_generation_mw"): [("RE 7", 120.0), ("RE 8", 60.0)],
            (0, 2, None, "max_generation_mw"): [("RE 7", 130.0)],
        }

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros,
                hydro_bounds,
                source_codes=_CODES,
                raise_to_minimum=True,
                labels=labels,
            )

        assert result is not None
        assert result["min_generation_mw"].to_pylist() == [120.0]
        assert result["max_generation_mw"].to_pylist() == [100.0]
        assert [(d.code, d.severity) for d in collected] == [
            ("hydro-bounds-clamped-to-declared-capacity", Severity.INFO),
            ("hydro-bounds-floor-above-declared-capacity", Severity.WARNING),
        ]
        floor = collected[1]
        assert floor.table is not None
        assert floor.table.rows == [
            [6, "Hydro 0", "Min generation (MW)", "RE 7", "2", 120.0, 100.0]
        ]

    def test_floor_within_written_precision_is_lowered_silently(self) -> None:
        hydros = _hydros(_hydro_with_envelope(0, generation=(0.0, 100.0)))
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "min_generation_mw": pa.array([100.00005], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            result = clamp_hydro_bounds_to_declared(
                hydros, hydro_bounds, source_codes=_CODES, raise_to_minimum=True
            )

        assert result is not None
        assert result["min_generation_mw"].to_pylist() == [100.0]
        assert collected == []


# ---------------------------------------------------------------------------
# Rule 41 — check_unit_group_envelope
# ---------------------------------------------------------------------------


class TestUnitGroupEnvelope:
    def test_single_mirror_group_holds_by_construction(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))

        with dx.collect() as collected:
            check_unit_group_envelope(hydros)

        assert collected == []

    def test_group_sum_exceeding_declared_cap_is_caught(self) -> None:
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=50.0,
                groups=[(60.0, 30.0), (60.0, 30.0)],  # sums to 120 / 60
            )
        )

        with dx.collect() as collected:
            check_unit_group_envelope(hydros)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        diag = errors[0]
        assert diag.code == "hydro-unit-group-envelope-exceeded"
        assert diag.table is not None
        by_column = {row[1]: row for row in diag.table.rows}
        assert by_column["max_turbined_m3s"][2] == 100.0  # declared
        assert by_column["max_turbined_m3s"][3] == 120.0  # group sum
        assert by_column["max_generation_mw"][2] == 50.0
        assert by_column["max_generation_mw"][3] == 60.0

    def test_value_inside_relative_tolerance_passes(self) -> None:
        """Rule 41's tolerance mirrors novomodelo's ENVELOPE_TOLERANCE = 1e-9 * max(|v|, 1.0)."""
        declared = 100.0
        tolerance = 1e-9 * max(abs(declared), 1.0)
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=declared,
                max_generation_mw=50.0,
                groups=[(declared + tolerance * 0.5, 50.0)],
            )
        )

        with dx.collect() as collected:
            check_unit_group_envelope(hydros)

        assert collected == []

    def test_value_outside_relative_tolerance_fails(self) -> None:
        declared = 100.0
        tolerance = 1e-9 * max(abs(declared), 1.0)
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=declared,
                max_generation_mw=50.0,
                groups=[(declared + tolerance * 10, 50.0)],
            )
        )

        with dx.collect() as collected:
            check_unit_group_envelope(hydros)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1


# ---------------------------------------------------------------------------
# Rule 45 — check_group_bound_envelope
# ---------------------------------------------------------------------------


class TestGroupBoundEnvelope:
    def test_none_table_passes_without_a_finding(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, None)

        assert collected == []

    def test_empty_table_passes_without_a_finding(self) -> None:
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([], type=pa.int32()),
                "hydro_unit_group_id": pa.array([], type=pa.int32()),
                "stage_id": pa.array([], type=pa.int32()),
                "max_generation_mw": pa.array([], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        assert collected == []

    def test_row_raising_the_groups_own_declared_max_is_caught(self) -> None:
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=50.0,
                groups=[(60.0, 30.0), (40.0, 20.0)],
            )
        )
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([2], type=pa.int32()),
                "max_generation_mw": pa.array([35.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        diag = errors[0]
        assert diag.code == "hydro-group-bounds-raises-declared-capacity"
        assert diag.table is not None
        row = diag.table.rows[0]
        # hydro, group, column, stages, declared, offending — all named.
        assert row[0] == 0
        assert row[1] == 0
        assert row[2] == "max_generation_mw"
        assert isinstance(row[3], str) and "2" in row[3]
        assert row[4] == 30.0
        assert row[5] == 35.0

    def test_row_at_or_below_the_groups_declared_max_passes(self) -> None:
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=50.0,
                groups=[(60.0, 30.0), (40.0, 20.0)],
            )
        )
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([0, 1], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "max_generation_mw": pa.array([30.0, 15.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        assert collected == []

    def test_a_groups_row_is_checked_against_its_own_declared_max_only(self) -> None:
        """The row is checked against *its own* group's declared max, not
        another group of the same plant — this is what distinguishes rule 45
        from rule 43 (:class:`TestHydroBoundsNoRaising`, the plant-envelope
        mirror)."""
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=50.0,
                groups=[(60.0, 30.0), (40.0, 20.0)],
            )
        )
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([0, 1], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                # Group 0's row (25) is under its own declared 30 — legal
                # even though it exceeds group 1's declared 20.
                "max_generation_mw": pa.array([25.0, 20.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        assert collected == []

    def test_unknown_group_id_is_skipped_without_a_finding(self) -> None:
        """Referential existence (does ``hydro_unit_group_id`` name a
        declared group) is out of scope for this rule — covered-by-
        construction while ``id = 0`` is the only group the bridge ever
        emits."""
        hydros = _hydros(_hydro(0, max_turbined_m3s=100.0, max_generation_mw=50.0))
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([7], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array([9999.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        assert collected == []

    def test_value_inside_relative_tolerance_passes(self) -> None:
        declared = 100.0
        tolerance = 1e-9 * max(abs(declared), 1.0)
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=declared,
                groups=[(100.0, declared)],
            )
        )
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array(
                    [declared + tolerance * 0.5], type=pa.float64()
                ),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        assert collected == []

    def test_value_outside_relative_tolerance_fails(self) -> None:
        declared = 100.0
        tolerance = 1e-9 * max(abs(declared), 1.0)
        hydros = _hydros(
            _hydro(
                0,
                max_turbined_m3s=100.0,
                max_generation_mw=declared,
                groups=[(100.0, declared)],
            )
        )
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array(
                    [declared + tolerance * 10], type=pa.float64()
                ),
            }
        )

        with dx.collect() as collected:
            check_group_bound_envelope(hydros, group_bounds)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1


# ---------------------------------------------------------------------------
# Rule 36 — check_bound_row_uniqueness
# ---------------------------------------------------------------------------


class TestBoundRowUniqueness:
    def test_duplicate_stage_wide_column_is_caught(self) -> None:
        table = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "max_turbined_m3s": pa.array([10.0, 20.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Hydro", "hydro_id", table)]

        with dx.collect() as collected:
            check_bound_row_uniqueness(families)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        assert errors[0].code == "bound-row-duplicate"
        assert errors[0].table is not None
        row = errors[0].table.rows[0]
        assert row[0] == "Hydro"
        assert row[1] == 0
        assert row[2] == 0
        assert row[4] == "max_turbined_m3s"

    def test_table_names_stage_and_block_and_carries_the_caption(self) -> None:
        table = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "max_turbined_m3s": pa.array([10.0, 20.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_bound_row_uniqueness([BoundFamily("Hydro", "hydro_id", table)])

        assert len(collected) == 1
        assert collected[0].table is not None
        assert collected[0].table.columns == [
            "Family",
            "Entity ID",
            "Stage",
            "Block",
            "Column",
        ]
        assert collected[0].table.caption == "Stage and block ids are 0-based."

    def test_stage_wide_row_and_per_block_rows_coexist(self) -> None:
        """A None-block base row plus Some(b) per-block rows on the same
        (entity, stage, column) is legal usage (the line_bounds
        convention), not a duplicate."""
        table = pa.table(
            {
                "line_id": pa.array([0, 0, 0], type=pa.int32()),
                "stage_id": pa.array([0, 0, 0], type=pa.int32()),
                "block_id": pa.array([None, 0, 1], type=pa.int32()),
                "direct_mw": pa.array([100.0, 80.0, 100.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Line", "line_id", table)]

        with dx.collect() as collected:
            check_bound_row_uniqueness(families)

        assert collected == []

    def test_disjoint_columns_on_same_key_are_not_duplicates(self) -> None:
        table = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "min_turbined_m3s": pa.array([1.0], type=pa.float64()),
                "max_turbined_m3s": pa.array([2.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Hydro", "hydro_id", table)]

        with dx.collect() as collected:
            check_bound_row_uniqueness(families)

        assert collected == []

    def test_absent_family_table_is_skipped_without_a_finding(self) -> None:
        families = [BoundFamily("Hydro", "hydro_id", None)]

        with dx.collect() as collected:
            check_bound_row_uniqueness(families)

        assert collected == []

    @pytest.mark.parametrize("copies", [2, 3])
    def test_a_repeated_bus_deficit_key_is_one_finding_whatever_its_depth(
        self, copies: int
    ) -> None:
        """The key alone repeats: the last segment's depth is null, and a null
        value must not hide the repeat; a key repeated more than twice is
        still one finding."""
        family = _deficit_family((0, 0, 0, 0, 125.0), *[(0, 0, 0, 1, None)] * copies)

        with dx.collect() as collected:
            check_bound_row_uniqueness([family])

        assert len(collected) == 1
        assert collected[0].code == "bound-row-duplicate"
        assert collected[0].severity is Severity.ERROR
        table = collected[0].table
        assert table is not None
        assert table.columns == [
            "Family",
            "Entity ID",
            "Group ID",
            "Stage",
            "Block",
            "Column",
        ]
        assert table.rows == [["Bus deficit", 0, 1, 0, 0, "-"]]

    def test_bus_deficit_keys_that_differ_do_not_repeat(self) -> None:
        family = _deficit_family(
            (0, 0, 0, 0, 125.0),
            (0, 0, 0, 1, None),
            (0, 0, 1, 1, None),
            (0, 1, 0, 1, None),
            (1, 0, 0, 1, None),
        )

        with dx.collect() as collected:
            check_bound_row_uniqueness([family])

        assert collected == []


# ---------------------------------------------------------------------------
# block_id range — check_bound_block_id_range
# ---------------------------------------------------------------------------


class TestBoundBlockIdRange:
    def test_out_of_range_block_id_is_caught(self) -> None:
        stages = _stages(3, 2)  # stage 0 -> 3 blocks, stage 1 -> 2 blocks
        table = pa.table(
            {
                "line_id": pa.array([1], type=pa.int32()),
                "stage_id": pa.array([1], type=pa.int32()),
                "block_id": pa.array([2], type=pa.int32()),  # stage 1 has 0..2
                "direct_mw": pa.array([10.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Line", "line_id", table)]

        with dx.collect() as collected:
            check_bound_block_id_range(stages, families)

        errors = [d for d in collected if d.severity is Severity.ERROR]
        assert len(errors) == 1
        diag = errors[0]
        assert diag.code == "bound-block-id-out-of-range"
        assert diag.table is not None
        assert diag.table.columns == [
            "Family",
            "Entity ID",
            "Stage",
            "Block",
            "Declared blocks",
        ]
        assert diag.table.caption == "Stage and block ids are 0-based."
        row = diag.table.rows[0]
        assert row[0] == "Line"
        assert row[1] == 1  # entity
        assert row[2] == 1  # stage
        assert row[3] == 2  # offending block_id
        assert row[4] == 2  # declared block count

    def test_in_range_block_id_passes(self) -> None:
        stages = _stages(3, 2)
        table = pa.table(
            {
                "line_id": pa.array([1, 2], type=pa.int32()),
                "stage_id": pa.array([0, 1], type=pa.int32()),
                "block_id": pa.array([2, 1], type=pa.int32()),
                "direct_mw": pa.array([10.0, 20.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Line", "line_id", table)]

        with dx.collect() as collected:
            check_bound_block_id_range(stages, families)

        assert collected == []

    def test_unknown_stage_id_is_skipped_without_a_finding(self) -> None:
        stages = _stages(3)
        table = pa.table(
            {
                "line_id": pa.array([1], type=pa.int32()),
                "stage_id": pa.array([99], type=pa.int32()),
                "block_id": pa.array([0], type=pa.int32()),
                "direct_mw": pa.array([10.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Line", "line_id", table)]

        with dx.collect() as collected:
            check_bound_block_id_range(stages, families)

        assert collected == []

    def test_family_without_block_id_column_is_skipped(self) -> None:
        stages = _stages(1)
        table = pa.table(
            {
                "thermal_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "max_generation_mw": pa.array([10.0], type=pa.float64()),
            }
        )
        families = [BoundFamily("Thermal", "thermal_id", table)]

        with dx.collect() as collected:
            check_bound_block_id_range(stages, families)

        assert collected == []

    def test_a_bus_deficit_key_out_of_range_is_one_finding_not_one_per_segment(
        self,
    ) -> None:
        family = _deficit_family((0, 0, 3, 0, 125.0), (0, 0, 3, 1, None))

        with dx.collect() as collected:
            check_bound_block_id_range(_stages(3), [family])

        assert len(collected) == 1
        assert collected[0].code == "bound-block-id-out-of-range"
        table = collected[0].table
        assert table is not None
        assert table.columns == [
            "Family",
            "Entity ID",
            "Stage",
            "Block",
            "Declared blocks",
        ]
        assert table.rows == [["Bus deficit", 0, 0, 3, 3]]

    def test_each_bus_deficit_key_out_of_range_is_reported_once(self) -> None:
        family = _deficit_family(
            (0, 0, 3, 0, 125.0),
            (0, 0, 3, 1, None),
            (0, 0, 4, 0, 125.0),
            (0, 0, 4, 1, None),
            (1, 0, 3, 0, 125.0),
        )

        with dx.collect() as collected:
            check_bound_block_id_range(_stages(3), [family])

        assert len(collected) == 1
        table = collected[0].table
        assert table is not None
        assert table.rows == [
            ["Bus deficit", 0, 0, 3, 3],
            ["Bus deficit", 0, 0, 4, 3],
            ["Bus deficit", 1, 0, 3, 3],
        ]

    def test_bus_deficit_rows_without_a_block_are_skipped(self) -> None:
        family = _deficit_family((0, 0, None, 0, 125.0), (0, 0, None, 1, None))

        with dx.collect() as collected:
            check_bound_block_id_range(_stages(3), [family])

        assert collected == []

    def test_a_bus_deficit_finding_shows_a_dash_under_another_familys_group_id(
        self,
    ) -> None:
        group_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "hydro_unit_group_id": pa.array([2], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "block_id": pa.array([3], type=pa.int32()),
                "max_generation_mw": pa.array([10.0], type=pa.float64()),
            }
        )
        families = [
            _deficit_family((0, 0, 3, 0, 125.0), (0, 0, 3, 1, None)),
            BoundFamily(
                "Hydro unit group",
                "hydro_id",
                group_bounds,
                group_column="hydro_unit_group_id",
            ),
        ]

        with dx.collect() as collected:
            check_bound_block_id_range(_stages(3), families)

        table = collected[0].table
        assert table is not None
        assert table.columns[2] == "Group ID"
        assert table.rows == [
            ["Bus deficit", 0, "-", 0, 3, 3],
            ["Hydro unit group", 0, 2, 0, 3, 3],
        ]


# ---------------------------------------------------------------------------
# Rule 38 — check_block_id_not_on_anticipated_thermal
# ---------------------------------------------------------------------------


class TestBlockIdNotOnAnticipatedThermal:
    def test_block_id_on_anticipated_thermal_is_caught(self) -> None:
        thermals = _thermals(_thermal(0, anticipated=True))
        thermal_bounds = pa.table(
            {
                "thermal_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([2], type=pa.int32()),
                "min_generation_mw": pa.array([10.0], type=pa.float64()),
                "max_generation_mw": pa.array([20.0], type=pa.float64()),
                "cost_per_mwh": pa.array([None], type=pa.float64()),
                "block_id": pa.array([1], type=pa.int32()),
            }
        )

        with dx.collect() as collected:
            check_block_id_not_on_anticipated_thermal(thermals, thermal_bounds)

        assert len(collected) == 1
        diag = collected[0]
        assert diag.severity is Severity.ERROR
        assert diag.code == "thermal-bound-block-id-on-anticipated"
        assert diag.table is not None
        assert diag.table.columns == ["Thermal ID", "Stage", "Block"]
        assert diag.table.caption == "Stage and block ids are 0-based."
        row = diag.table.rows[0]
        assert row[0] == 0  # thermal id
        assert row[1] == 2  # stage
        assert row[2] == 1  # block_id

    def test_block_id_without_anticipated_config_passes(self) -> None:
        """Same table shape, but no thermal declares anticipated_config."""
        thermals = _thermals(_thermal(0, anticipated=False))
        thermal_bounds = pa.table(
            {
                "thermal_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([2], type=pa.int32()),
                "min_generation_mw": pa.array([10.0], type=pa.float64()),
                "max_generation_mw": pa.array([20.0], type=pa.float64()),
                "cost_per_mwh": pa.array([None], type=pa.float64()),
                "block_id": pa.array([1], type=pa.int32()),
            }
        )

        with dx.collect() as collected:
            check_block_id_not_on_anticipated_thermal(thermals, thermal_bounds)

        assert collected == []

    def test_anticipated_thermal_with_no_block_id_rows_passes(self) -> None:
        """An anticipated thermal is fine as long as its own rows stay
        stage-level; another thermal's block_id row is not its problem."""
        thermals = _thermals(_thermal(0, anticipated=True), _thermal(1))
        thermal_bounds = pa.table(
            {
                "thermal_id": pa.array([0, 1], type=pa.int32()),
                "stage_id": pa.array([0, 0], type=pa.int32()),
                "min_generation_mw": pa.array([10.0, 5.0], type=pa.float64()),
                "max_generation_mw": pa.array([20.0, 15.0], type=pa.float64()),
                "cost_per_mwh": pa.array([5.0, None], type=pa.float64()),
                "block_id": pa.array([None, 0], type=pa.int32()),
            }
        )

        with dx.collect() as collected:
            check_block_id_not_on_anticipated_thermal(thermals, thermal_bounds)

        assert collected == []

    def test_absent_block_id_column_is_not_applicable(self) -> None:
        thermals = _thermals(_thermal(0, anticipated=True))
        thermal_bounds = pa.table(
            {
                "thermal_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "min_generation_mw": pa.array([10.0], type=pa.float64()),
                "max_generation_mw": pa.array([20.0], type=pa.float64()),
                "cost_per_mwh": pa.array([5.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_block_id_not_on_anticipated_thermal(thermals, thermal_bounds)

        assert collected == []

    def test_absent_thermal_bounds_table_is_not_applicable(self) -> None:
        thermals = _thermals(_thermal(0, anticipated=True))

        with dx.collect() as collected:
            check_block_id_not_on_anticipated_thermal(thermals, None)

        assert collected == []


def _diversion_bounds(
    rows: list[tuple[int, int, float | None, float | None]],
) -> pa.Table:
    """``hydro_bounds`` rows of ``(hydro_id, stage_id, min, max)`` diversion."""
    return pa.table(
        {
            "hydro_id": pa.array([r[0] for r in rows], type=pa.int32()),
            "stage_id": pa.array([r[1] for r in rows], type=pa.int32()),
            "min_diversion_m3s": pa.array([r[2] for r in rows], type=pa.float64()),
            "max_diversion_m3s": pa.array([r[3] for r in rows], type=pa.float64()),
        }
    )


def _diverting_hydro(hydro_id: int, *, channel: bool) -> dict:
    entry: dict = {"id": hydro_id, "name": f"Hydro {hydro_id}", "diversion": None}
    if channel:
        entry["diversion"] = {"downstream_id": 9, "max_flow_m3s": 100.0}
    return entry


class TestDiversionHasChannel:
    def test_ceiling_without_channel_is_caught(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=False))
        bounds = _diversion_bounds([(0, 0, 0.0, 25.0), (0, 1, 0.0, 34.0)])

        with dx.collect() as collected:
            check_diversion_has_channel(hydros, bounds)

        assert len(collected) == 1
        diag = collected[0]
        assert diag.severity is Severity.ERROR
        assert diag.code == "hydro-diversion-without-channel"
        assert diag.table is not None
        assert diag.table.rows == [[0, "Hydro 0", "max_diversion_m3s", "0-1", 34.0]]

    def test_floor_without_channel_is_caught(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=False))
        bounds = _diversion_bounds([(0, 2, 6.0, 6.0)])

        with dx.collect() as collected:
            check_diversion_has_channel(hydros, bounds)

        assert len(collected) == 1
        assert collected[0].table is not None
        assert [row[2] for row in collected[0].table.rows] == [
            "min_diversion_m3s",
            "max_diversion_m3s",
        ]

    def test_diversion_with_channel_passes(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=True))
        bounds = _diversion_bounds([(0, 0, 6.0, 25.0)])

        with dx.collect() as collected:
            check_diversion_has_channel(hydros, bounds)

        assert collected == []

    def test_closed_or_unset_diversion_without_channel_passes(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=False))
        bounds = _diversion_bounds([(0, 0, 0.0, 0.0), (0, 1, None, None)])

        with dx.collect() as collected:
            check_diversion_has_channel(hydros, bounds)

        assert collected == []

    def test_absent_diversion_columns_are_not_applicable(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=False))
        bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([0], type=pa.int32()),
                "min_storage_hm3": pa.array([5.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_diversion_has_channel(hydros, bounds)

        assert collected == []

    def test_absent_hydro_bounds_table_is_not_applicable(self) -> None:
        with dx.collect() as collected:
            check_diversion_has_channel(_hydros(), None)

        assert collected == []

    def test_gate_refuses_a_diversion_without_channel(self) -> None:
        hydros = _hydros(_diverting_hydro(0, channel=False))
        bounds = _diversion_bounds([(0, 0, 0.0, 25.0)])

        with pytest.raises(EmissionCheckError) as exc_info:
            run_and_gate(lambda: check_diversion_has_channel(hydros, bounds))

        assert "hydro-diversion-without-channel" in str(exc_info.value)


def _buses(*curves: list[float] | None) -> dict:
    """``buses.json`` whose bus ``i`` lists the ``i``-th curve of costs as its
    own ``deficit_segments``, or none when that curve is ``None``."""
    entries: list[dict] = []
    for bus_id, costs in enumerate(curves):
        entry: dict = {"id": bus_id, "name": f"Bus {bus_id}"}
        if costs is not None:
            entry["deficit_segments"] = [
                {"depth_mw": None if i == len(costs) - 1 else 100.0, "cost": cost}
                for i, cost in enumerate(costs)
            ]
        entries.append(entry)
    return {"buses": entries}


_TWO_TIER = [500.0, 5000.0]
_NAN = float("nan")
_INF = float("inf")


def _curve_findings(buses: dict, bus_deficit: pa.Table | None) -> list[dx.Diagnostic]:
    with dx.collect() as collected:
        check_bus_deficit_curves(buses, bus_deficit)
    return list(collected)


class TestBusDeficitCurves:
    @pytest.mark.parametrize(
        ("curves", "rows"),
        [
            pytest.param(
                [_TWO_TIER],
                [(0, 0, None, 0, 100.0), (0, 0, None, 1, None)],
                id="valid-curve",
            ),
            pytest.param(
                [_TWO_TIER],
                [(0, 0, None, 0, 0.0), (0, 0, None, 1, None)],
                id="zero-depth",
            ),
            pytest.param(
                [_TWO_TIER],
                [(9, 0, None, 0, -5.0)],
                id="undeclared-bus-is-skipped",
            ),
            pytest.param(
                [_TWO_TIER, None],
                [(1, 0, None, 0, -5.0)],
                id="bus-without-its-own-list-is-skipped",
            ),
            pytest.param(
                [[500.0, _NAN]],
                [(0, 0, None, 0, 100.0), (0, 0, None, 1, None)],
                id="nan-cost",
            ),
            pytest.param(
                [[500.0, _INF]],
                [(0, 0, None, 0, 100.0), (0, 0, None, 1, None)],
                id="infinite-cost",
            ),
        ],
    )
    def test_a_curve_novomodelo_accepts_gives_no_finding(
        self, curves: list[list[float] | None], rows: list[tuple]
    ) -> None:
        assert _curve_findings(_buses(*curves), _deficit_rows(*rows)) == []

    def test_no_table_gives_no_finding(self) -> None:
        assert _curve_findings(_buses(_TWO_TIER), None) == []

    def test_an_empty_table_gives_no_finding(self) -> None:
        empty = _deficit_rows((0, 0, None, 0, 100.0)).slice(0, 0)

        assert _curve_findings(_buses(_TWO_TIER), empty) == []

    @pytest.mark.parametrize(
        ("rows", "listed"),
        [
            pytest.param([(0, 0, None, 0, 100.0)], "0", id="missing"),
            pytest.param(
                [(0, 0, None, 0, 100.0), (0, 0, None, 2, None)], "0, 2", id="gapped"
            ),
            pytest.param(
                [(0, 0, None, 0, 100.0), (0, 0, None, 1, 200.0), (0, 0, None, 2, None)],
                "0, 1, 2",
                id="extra",
            ),
        ],
    )
    def test_a_key_that_lacks_or_adds_a_segment_is_incomplete(
        self, rows: list[tuple], listed: str
    ) -> None:
        findings = _curve_findings(_buses(_TWO_TIER), _deficit_rows(*rows))

        assert [(d.code, d.severity) for d in findings] == [
            ("bus-deficit-curve-incomplete", Severity.ERROR)
        ]
        assert findings[0].table is not None
        assert findings[0].table.rows == [[0, 0, "stage-wide", listed, 2]]

    def test_an_incomplete_key_is_not_curve_checked(self) -> None:
        findings = _curve_findings(
            _buses(_TWO_TIER), _deficit_rows((0, 0, None, 0, -5.0))
        )

        assert [d.code for d in findings] == ["bus-deficit-curve-incomplete"]

    def test_a_repeated_segment_is_left_to_the_duplicate_check(self) -> None:
        """Indices 0, 1, 1 cover the curve, and the repeat is the duplicate
        check's; the negative depth would be a defect if the key were curve-checked."""
        rows = _deficit_rows(
            (0, 0, None, 0, -5.0), (0, 0, None, 1, None), (0, 0, None, 1, None)
        )

        assert _curve_findings(_buses(_TWO_TIER), rows) == []

    @pytest.mark.parametrize("block", [None, 2])
    @pytest.mark.parametrize(
        ("costs", "depths", "segment", "words"),
        [
            pytest.param(
                [500.0, 0.0],
                (100.0, None),
                1,
                "Cost not positive",
                id="cost-not-positive",
            ),
            pytest.param(
                [500.0, 5000.0],
                (100.0, 200.0),
                1,
                "Depth on the last segment",
                id="depth-on-the-last-segment",
            ),
            pytest.param(
                [500.0, 5000.0, 4000.0],
                (100.0, 200.0, None),
                2,
                "Cost not above the previous segment",
                id="cost-not-above-the-previous",
            ),
            pytest.param(
                [500.0, 5000.0, 9000.0],
                (100.0, None, None),
                1,
                "No depth before the last segment",
                id="no-depth-before-the-last",
            ),
            pytest.param(
                [500.0, 5000.0],
                (_INF, None),
                0,
                "Depth not finite",
                id="infinite-depth",
            ),
            pytest.param(
                [500.0, 5000.0],
                (_NAN, None),
                0,
                "Depth not finite",
                id="nan-depth",
            ),
            pytest.param(
                [500.0, 5000.0],
                (-5.0, None),
                0,
                "Depth below zero",
                id="depth-below-zero",
            ),
            pytest.param(
                [0.0, 5000.0],
                (-5.0, None),
                0,
                "Cost not positive",
                id="cost-outranks-depth",
            ),
            pytest.param(
                [5000.0, 500.0],
                (-5.0, None),
                1,
                "Cost not above the previous segment",
                id="cost-order-outranks-depth",
            ),
        ],
    )
    def test_a_curve_novomodelo_rejects_names_its_first_defect(
        self,
        costs: list[float],
        depths: tuple[float | None, ...],
        segment: int,
        words: str,
        block: int | None,
    ) -> None:
        rows = _deficit_rows(
            *((0, 0, block, index, depth) for index, depth in enumerate(depths))
        )

        findings = _curve_findings(_buses(costs), rows)

        assert [(d.code, d.severity) for d in findings] == [
            ("bus-deficit-curve-invalid", Severity.ERROR)
        ]
        assert findings[0].table is not None
        cell = "stage-wide" if block is None else block
        assert findings[0].table.rows == [[0, 0, cell, segment, words]]

    def test_a_segment_the_rows_list_out_of_order_is_paired_with_its_own_cost(
        self,
    ) -> None:
        rows = _deficit_rows((0, 0, None, 1, None), (0, 0, None, 0, -5.0))

        findings = _curve_findings(_buses(_TWO_TIER), rows)

        assert findings[0].table is not None
        assert findings[0].table.rows == [[0, 0, "stage-wide", 0, "Depth below zero"]]

    @pytest.mark.parametrize(
        "buses",
        [
            pytest.param({}, id="no-bus-list"),
            pytest.param({"buses": None}, id="bus-list-not-a-list"),
            pytest.param({"buses": ["bus 0"]}, id="entry-not-a-mapping"),
            pytest.param(
                {"buses": [{"id": "0", "deficit_segments": [{"cost": 500.0}]}]},
                id="id-not-an-int",
            ),
            pytest.param(
                {"buses": [{"id": 0, "deficit_segments": "none"}]},
                id="segments-not-a-list",
            ),
            pytest.param(
                {"buses": [{"id": 0, "deficit_segments": [{"depth_mw": None}]}]},
                id="segment-without-a-cost",
            ),
        ],
    )
    def test_a_malformed_bus_entry_is_skipped(self, buses: dict) -> None:
        rows = _deficit_rows((0, 0, None, 0, -5.0))

        assert _curve_findings(buses, rows) == []

    def test_each_finding_leads_with_ids_and_follows_the_sorted_key_order(
        self,
    ) -> None:
        """Rows come block 1 before the stage-wide key, and a key's segments
        in reverse; each table lists the stage-wide key first."""
        rows = _deficit_rows(
            (0, 1, 1, 1, None),
            (0, 1, 1, 0, -5.0),
            (0, 1, None, 0, -5.0),
            (0, 1, None, 1, None),
            (0, 0, 1, 0, 100.0),
            (0, 0, None, 0, 100.0),
        )

        findings = _curve_findings(_buses(_TWO_TIER), rows)

        assert [d.code for d in findings] == [
            "bus-deficit-curve-incomplete",
            "bus-deficit-curve-invalid",
        ]
        assert [d.title for d in findings] == [
            "Deficit depth curves with a segment missing or extra (2)",
            "Deficit depth curves Novomodelo rejects (2)",
        ]
        for finding in findings:
            assert finding.severity is Severity.ERROR
            assert finding.category == "Converted case checks"
            assert (
                "constraints/penalty_overrides_bus_deficit.parquet" in finding.summary
            )
            assert "system/buses.json" in finding.summary
            assert finding.table is not None
            assert finding.table.caption == "Stage and block ids are 0-based."
        incomplete, invalid = (d.table for d in findings)
        assert incomplete is not None
        assert incomplete.columns == [
            "Bus ID",
            "Stage",
            "Block",
            "Segments listed",
            "Segments on the bus",
        ]
        assert incomplete.rows == [
            [0, 0, "stage-wide", "0", 2],
            [0, 0, 1, "0", 2],
        ]
        assert invalid is not None
        assert invalid.columns == ["Bus ID", "Stage", "Block", "Segment", "Defect"]
        assert invalid.rows == [
            [0, 1, "stage-wide", 0, "Depth below zero"],
            [0, 1, 1, 0, "Depth below zero"],
        ]


# ---------------------------------------------------------------------------
# run_and_gate
# ---------------------------------------------------------------------------


class TestRunAndGate:
    def test_error_diagnostic_raises_emission_check_error_naming_the_code(
        self,
    ) -> None:
        def run_checks() -> None:
            dx.emit(
                dx.Diagnostic(
                    code="synthetic-error",
                    severity=Severity.ERROR,
                    category="Emission self-checks",
                    title="Synthetic error",
                    summary="a synthetic ERROR finding for run_and_gate",
                ),
                logger=_LOG,
            )

        with pytest.raises(EmissionCheckError) as exc_info:
            run_and_gate(run_checks)

        assert "synthetic-error" in str(exc_info.value)

    def test_warning_and_info_only_returns_none(self) -> None:
        def run_checks() -> None:
            dx.emit(
                dx.Diagnostic(
                    code="synthetic-warning",
                    severity=Severity.WARNING,
                    category="Emission self-checks",
                    title="Synthetic warning",
                    summary="a synthetic WARNING finding for run_and_gate",
                ),
                logger=_LOG,
            )
            dx.emit(
                dx.Diagnostic(
                    code="synthetic-info",
                    severity=Severity.INFO,
                    category="Emission self-checks",
                    title="Synthetic info",
                    summary="a synthetic INFO finding for run_and_gate",
                ),
                logger=_LOG,
            )

        assert run_and_gate(run_checks) is None
