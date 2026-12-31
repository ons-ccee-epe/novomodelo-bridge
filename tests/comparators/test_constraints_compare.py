"""Branch coverage for ``comparators.constraints`` and ``comparators.newave.constraints``.

Uses the committed converted-Novomodelo-input fixture (``generic_constraints.json``)
and a NEWAVE ``MEDIAS-USIH.CSV`` result under ``fixtures/constraints_compare/``,
plus an in-test echo, simulation parquet, ``hydros.json`` and ``stages.json``
(built under ``tmp_path`` rather than committed) to exercise the resolved-view
loader, the bound-resolution helpers and both ``evaluate_lhs_*`` entry points.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.comparators.constraints import (
    _resolve_bound,
    evaluate_lhs_novomodelo,
    per_stage_bounds,
    stage_bounds_novomodelo,
)
from novomodelo_bridge.comparators.newave.constraints import evaluate_lhs_newave
from novomodelo_bridge.comparators.newave.readers import read_medias_hydro
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.novomodelo.constraint_expr import (
    TERMS_SCHEMA,
    ResolvedGenericConstraints,
)
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_generic_constraints,
    read_novomodelo_resolved_generic_constraints,
)
from tests.conftest import hydro_with_group, write_generic_constraint_echo

_NOVOMODELO_INPUT_DIR = (
    Path(__file__).parent.parent
    / "fixtures"
    / "constraints_compare"
    / "novomodelo_input"
)
_NEWAVE_DIR = (
    Path(__file__).parent.parent / "fixtures" / "constraints_compare" / "newave"
)

# ``fixtures/constraints_compare/novomodelo_input/constraints/generic_constraints.json``:
# constraint 0 = non-VminOP generation sum (RE-style, "<=" bound); constraints
# 1 and 2 = the stage-0 and stage-1 members of one VminOP family, shown merged
# under id 1.
_NON_VMINOP_ID = 0
_VMINOP_ID = 1

_EMPTY_LINE_MEANS = pl.DataFrame(
    schema={
        "from_submarket_code": pl.Int64,
        "to_submarket_code": pl.Int64,
        "from_name": pl.Utf8,
        "to_name": pl.Utf8,
        "stage": pl.Int64,
        "variable": pl.Utf8,
        "value": pl.Float64,
    }
)


def _hydros(
    deck: tuple[int, ...] = (10, 20), case: tuple[int, ...] = (10, 20)
) -> Alignment:
    return align_by_code(
        "hydro",
        [CodedEntity(code, f"H{code}") for code in deck],
        [CodedEntity(code, f"H{code}") for code in case],
    )


_NO_LINES = LineAlignment((), (), ())


def _write_case(
    tmp_path: Path, *, flags: Mapping[int, tuple[bool, bool, bool]] | None = None
) -> tuple[Path, Path]:
    """A converted case (fixture constraints, hydros, stages) plus its run output.

    The echo carries novomodelo's coefficients: 1.0 on each generation term, the
    integrated ρ (2.0 / 2.5 MWh/hm³) on the useful-volume term, whose bound holds
    the ``2.0 · 100`` / ``2.5 · 100`` dead-volume energy.
    """
    case_dir = tmp_path / "case"
    output_dir = case_dir / "output"
    shutil.copytree(_NOVOMODELO_INPUT_DIR / "constraints", case_dir / "constraints")
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "hydros.json").write_text(
        json.dumps(
            {
                "hydros": [
                    hydro_with_group(
                        10,
                        0,
                        reservoir={"min_storage_hm3": 100.0, "max_storage_hm3": 500.0},
                    ),
                    hydro_with_group(
                        20,
                        0,
                        reservoir={"min_storage_hm3": 50.0, "max_storage_hm3": 500.0},
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )
    (case_dir / "stages.json").write_text(
        json.dumps(
            {
                "stages": [
                    {"id": 0, "blocks": [{"id": 0, "hours": 744.0}]},
                    {"id": 1, "blocks": [{"id": 0, "hours": 696.0}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    useful = "hydro_useful_volume_final(id=10, block=all)"
    write_generic_constraint_echo(
        output_dir,
        [
            (
                0,
                "RE_generation_sum",
                0,
                0,
                "hydro_generation(id=10, bus=all, block=0)",
                1.0,
                None,
                200.0,
            ),
            (
                0,
                "RE_generation_sum",
                0,
                0,
                "hydro_generation(id=20, bus=all, block=0)",
                1.0,
                None,
                200.0,
            ),
            (
                0,
                "RE_generation_sum",
                1,
                0,
                "hydro_generation(id=10, bus=all, block=0)",
                1.0,
                None,
                210.0,
            ),
            (
                0,
                "RE_generation_sum",
                1,
                0,
                "hydro_generation(id=20, bus=all, block=0)",
                1.0,
                None,
                210.0,
            ),
            (1, "VminOP_SUDESTE", 0, None, useful, 2.0, 300.0, None),
            (1, "VminOP_SUDESTE", 1, None, useful, 2.5, 400.0, None),
        ],
        flags=flags,
    )
    sim_dir = output_dir / "simulation" / "hydros" / "scenario_id=0"
    sim_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "stage_id": pa.array([0, 0, 1, 1], type=pa.int32()),
                "block_id": pa.array([0, 0, 0, 0], type=pa.int32()),
                "hydro_id": pa.array([10, 20, 10, 20], type=pa.int32()),
                "storage_final_hm3": pa.array([500.0, 300.0, 480.0, 290.0]),
                "generation_mw": pa.array([95.0, 88.0, 97.0, 90.0]),
            }
        ),
        sim_dir / "data.parquet",
    )
    return case_dir, output_dir


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


class TestLoadGenericConstraints:
    def test_parses_sense_free_constraints(self) -> None:
        constraints = read_novomodelo_generic_constraints(_NOVOMODELO_INPUT_DIR)
        assert {c["id"] for c in constraints} == {0, 1}
        assert all("sense" not in c for c in constraints)

    def test_degrades_to_empty_list_on_missing_file(self, tmp_path: Path) -> None:
        assert read_novomodelo_generic_constraints(tmp_path) == []

    def test_degrades_to_empty_list_and_warns_on_malformed_json(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "constraints" / "generic_constraints.json"
        path.parent.mkdir(parents=True)
        path.write_text("{not valid json", encoding="utf-8")

        with dx.collect() as collected:
            constraints = read_novomodelo_generic_constraints(tmp_path)

        assert constraints == []
        assert [(d.code, d.severity, d.title) for d in collected] == [
            (
                "report-file-unreadable",
                dx.Severity.WARNING,
                "constraints/generic_constraints.json could not be read",
            )
        ]


class TestLoadResolvedGenericConstraints:
    def test_shows_each_stage_vminop_bound_as_useful_energy(
        self, tmp_path: Path
    ) -> None:
        case_dir, output_dir = _write_case(tmp_path)

        resolved = read_novomodelo_resolved_generic_constraints(case_dir, output_dir)

        assert [(c["id"], c["name"]) for c in resolved.constraints] == [
            (_NON_VMINOP_ID, "RE_generation_sum"),
            (_VMINOP_ID, "VminOP_SUDESTE"),
        ]
        vminop = resolved.bounds.filter(pl.col("constraint_id") == _VMINOP_ID)
        assert vminop["bound_lower"].to_list() == [300.0 - 200.0, 400.0 - 250.0]

    def test_no_echo_leaves_no_bounds(self, tmp_path: Path) -> None:
        shutil.copytree(_NOVOMODELO_INPUT_DIR / "constraints", tmp_path / "constraints")

        resolved = read_novomodelo_resolved_generic_constraints(
            tmp_path, tmp_path / "output"
        )

        assert len(resolved.constraints) == 2
        assert resolved.bounds.is_empty()

    @pytest.mark.parametrize("missing", ["rows.parquet", "terms.parquet"])
    def test_a_missing_echo_file_is_reported_and_leaves_no_bounds(
        self, tmp_path: Path, missing: str
    ) -> None:
        case_dir, output_dir = _write_case(tmp_path)
        (output_dir / "generic_constraints" / missing).unlink()

        with dx.collect() as collected:
            resolved = read_novomodelo_resolved_generic_constraints(
                case_dir, output_dir
            )

        assert resolved.terms.is_empty()
        assert resolved.bounds.is_empty()
        assert [(d.code, d.title) for d in collected] == [
            ("report-file-missing", f"output/generic_constraints/{missing} not found")
        ]

    def test_a_case_without_flagged_rows_reports_nothing(self, tmp_path: Path) -> None:
        with dx.collect() as collected:
            read_novomodelo_resolved_generic_constraints(*_write_case(tmp_path))

        assert collected == []

    def test_the_constraints_whose_limits_are_not_drawn_are_listed_in_one_info(
        self, tmp_path: Path
    ) -> None:
        case_dir, output_dir = _write_case(
            tmp_path, flags={_VMINOP_ID: (True, False, True)}
        )

        with dx.collect() as collected:
            read_novomodelo_resolved_generic_constraints(case_dir, output_dir)

        [diag] = collected
        assert (diag.code, diag.severity, diag.title) == (
            "generic-constraint-limit-not-drawn",
            dx.Severity.INFO,
            "Generic constraint limits not drawn (1)",
        )
        assert diag.table is not None
        assert diag.table.columns == ["Constraint ID", "Name", "Reason"]
        assert diag.table.rows == [
            [
                _VMINOP_ID,
                "VminOP_SUDESTE",
                "Activation condition, lower bound per solve",
            ]
        ]

    def test_a_conditional_row_draws_no_stage_limit(self, tmp_path: Path) -> None:
        case_dir, output_dir = _write_case(
            tmp_path, flags={_VMINOP_ID: (False, False, True)}
        )
        resolved = read_novomodelo_resolved_generic_constraints(case_dir, output_dir)

        bounds = stage_bounds_novomodelo(resolved, output_dir)

        assert bounds.select("constraint_id", "bound_lower", "bound_upper").rows() == [
            (_NON_VMINOP_ID, None, 200.0),
            (_NON_VMINOP_ID, None, 210.0),
            (_VMINOP_ID, None, None),
            (_VMINOP_ID, None, None),
        ]


# ---------------------------------------------------------------------------
# Bound resolution
# ---------------------------------------------------------------------------


class TestResolveBound:
    def test_lower_only_resolves_to_ge(self) -> None:
        resolved = _resolve_bound(100.0, None)
        assert resolved.value == 100.0
        assert resolved.shape == ">="

    def test_upper_only_resolves_to_le(self) -> None:
        resolved = _resolve_bound(None, 200.0)
        assert resolved.value == 200.0
        assert resolved.shape == "<="

    def test_equal_endpoints_resolve_to_eq(self) -> None:
        resolved = _resolve_bound(300.0, 300.0)
        assert resolved.value == 300.0
        assert resolved.shape == "=="

    def test_distinct_endpoints_resolve_to_range_using_upper(self) -> None:
        resolved = _resolve_bound(100.0, 200.0)
        assert resolved.value == 200.0
        assert resolved.shape == "range"


class TestPerStageBounds:
    def test_resolves_both_constraints(self, tmp_path: Path) -> None:
        bounds = read_novomodelo_resolved_generic_constraints(
            *_write_case(tmp_path)
        ).bounds
        resolved = per_stage_bounds(bounds)
        assert resolved[_NON_VMINOP_ID][0].shape == "<="
        assert resolved[_NON_VMINOP_ID][0].value == 200.0
        assert resolved[_VMINOP_ID][0].shape == ">="
        assert resolved[_VMINOP_ID][0].value == 100.0

    def test_max_stage_drops_later_stages(self, tmp_path: Path) -> None:
        bounds = read_novomodelo_resolved_generic_constraints(
            *_write_case(tmp_path)
        ).bounds
        resolved = per_stage_bounds(bounds, max_stage=0)
        assert set(resolved[_NON_VMINOP_ID]) == {0}

    def test_empty_bounds_yields_empty_dict(self) -> None:
        empty = pl.DataFrame(
            schema={
                "constraint_id": pl.Int32,
                "stage_id": pl.Int32,
                "block_id": pl.Int32,
                "bound_lower": pl.Float64,
                "bound_upper": pl.Float64,
            }
        )
        assert per_stage_bounds(empty) == {}


# ---------------------------------------------------------------------------
# evaluate_lhs_newave / evaluate_lhs_novomodelo
# ---------------------------------------------------------------------------


class TestEvaluateLhsNewave:
    def _lhs(
        self,
        tmp_path: Path,
        *,
        hydros: Alignment | None = None,
        medias: pl.DataFrame | None = None,
    ) -> dict[tuple[int, int], float]:
        resolved = read_novomodelo_resolved_generic_constraints(*_write_case(tmp_path))
        lhs = evaluate_lhs_newave(
            resolved,
            read_medias_hydro(_NEWAVE_DIR) if medias is None else medias,
            _EMPTY_LINE_MEANS,
            _hydros() if hydros is None else hydros,
            _NO_LINES,
            1,
        )
        return {
            (r["constraint_id"], r["stage_id"]): r["lhs_value"]
            for r in lhs.iter_rows(named=True)
        }

    def test_evaluates_non_vminop_generation_sum(self, tmp_path: Path) -> None:
        rows = self._lhs(tmp_path)
        # GHIDUH(hydro 10) + GHIDUH(hydro 20) per stage: 100+90, 102+92.
        assert rows[(_NON_VMINOP_ID, 0)] == 190.0
        assert rows[(_NON_VMINOP_ID, 1)] == 194.0

    def test_vminop_weights_varmuh_by_novomodelo_coefficient(
        self, tmp_path: Path
    ) -> None:
        rows = self._lhs(tmp_path)
        # novomodelo's integrated ρ × VARMUH(hydro 10), the useful stored volume.
        assert rows[(_VMINOP_ID, 0)] == pytest.approx(2.0 * 40.0)
        assert rows[(_VMINOP_ID, 1)] == pytest.approx(2.5 * 42.0)

    def test_a_term_on_a_hydro_the_deck_lacks_is_left_out(self, tmp_path: Path) -> None:
        medias = read_medias_hydro(_NEWAVE_DIR).filter(pl.col("newave_code") == 10)

        rows = self._lhs(tmp_path, hydros=_hydros(deck=(10,)), medias=medias)

        assert rows[(_NON_VMINOP_ID, 0)] == 100.0
        assert rows[(_NON_VMINOP_ID, 1)] == 102.0

    @pytest.mark.parametrize(("deck", "omits"), [((10,), True), ((10, 20), False)])
    def test_a_sum_that_leaves_a_term_out_is_marked(
        self, tmp_path: Path, deck: tuple[int, ...], omits: bool
    ) -> None:
        resolved = read_novomodelo_resolved_generic_constraints(*_write_case(tmp_path))

        lhs = evaluate_lhs_newave(
            resolved,
            read_medias_hydro(_NEWAVE_DIR),
            _EMPTY_LINE_MEANS,
            _hydros(deck=deck),
            _NO_LINES,
            1,
        )

        summed = lhs.filter(pl.col("constraint_id") == _NON_VMINOP_ID)
        assert summed["omits_terms"].to_list() == [omits, omits]

    def test_a_deck_hydro_without_a_value_leaves_the_stage_out(
        self, tmp_path: Path
    ) -> None:
        medias = read_medias_hydro(_NEWAVE_DIR).filter(pl.col("newave_code") == 10)

        rows = self._lhs(tmp_path, medias=medias)

        assert sorted({constraint for constraint, _ in rows}) == [_VMINOP_ID]

    def test_a_constraint_only_on_hydros_the_deck_lacks_has_no_row(
        self, tmp_path: Path
    ) -> None:
        assert self._lhs(tmp_path, hydros=_hydros(deck=())) == {}

    def test_a_line_term_reads_the_deck_line_in_the_case_direction(self) -> None:
        buses = align_by_code(
            "bus",
            [CodedEntity(1, "A"), CodedEntity(2, "B")],
            [CodedEntity(1, "A"), CodedEntity(2, "B"), CodedEntity(3, "C")],
        )
        lines = align_lines(
            [LineEnds(0, "1_2", 1, 2)],
            [LineEnds(7, "2_1", 2, 1), LineEnds(8, "1_3", 1, 3)],
            buses,
        )
        terms = pl.DataFrame(
            [
                {
                    "constraint_id": 0,
                    "stage_id": 0,
                    "block_id": 0,
                    "term_index": index,
                    "variable_kind": "line_exchange",
                    "entity_id": line_id,
                    "term_block_id": 0,
                    "bus_id": None,
                    "coefficient": 2.0,
                }
                for index, line_id in enumerate((7, 8))
            ],
            schema=TERMS_SCHEMA,
        )
        means = pl.DataFrame(
            [(1, 2, "A", "B", 1, "net_flow_mw", 100.0)],
            schema=_EMPTY_LINE_MEANS.schema,
            orient="row",
        )

        lhs = evaluate_lhs_newave(
            ResolvedGenericConstraints([], terms, pl.DataFrame(), {}),
            pl.DataFrame(),
            means,
            _hydros(),
            lines,
            1,
        )

        assert lhs.rows() == [(0, 0, -200.0, True)]

    def test_degrades_to_empty_frame_without_echo(self, tmp_path: Path) -> None:
        shutil.copytree(_NOVOMODELO_INPUT_DIR / "constraints", tmp_path / "constraints")
        resolved = read_novomodelo_resolved_generic_constraints(
            tmp_path, tmp_path / "output"
        )
        lhs = evaluate_lhs_newave(
            resolved,
            read_medias_hydro(_NEWAVE_DIR),
            _EMPTY_LINE_MEANS,
            _hydros(),
            _NO_LINES,
            1,
        )
        assert lhs.is_empty()


class TestEvaluateLhsNovomodelo:
    def test_evaluates_both_constraints_from_simulation(self, tmp_path: Path) -> None:
        case_dir, output_dir = _write_case(tmp_path)
        resolved = read_novomodelo_resolved_generic_constraints(case_dir, output_dir)

        lhs = evaluate_lhs_novomodelo(resolved, output_dir)

        rows = {
            (r["constraint_id"], r["stage_id"]): r["lhs_value"]
            for r in lhs.iter_rows(named=True)
        }
        # constraint 0: generation_mw(hydro 10) + generation_mw(hydro 20).
        assert rows[(_NON_VMINOP_ID, 0)] == 95.0 + 88.0
        assert rows[(_NON_VMINOP_ID, 1)] == 97.0 + 90.0
        # VminOP: novomodelo's integrated ρ × (storage_final − min_storage), useful energy.
        assert rows[(_VMINOP_ID, 0)] == 2.0 * (500.0 - 100.0)
        assert rows[(_VMINOP_ID, 1)] == 2.5 * (480.0 - 100.0)

    def test_a_run_without_simulation_is_empty_and_reports_nothing(
        self, tmp_path: Path
    ) -> None:
        case_dir, output_dir = _write_case(tmp_path)
        resolved = read_novomodelo_resolved_generic_constraints(case_dir, output_dir)
        shutil.rmtree(output_dir / "simulation")

        with dx.collect() as collected:
            lhs = evaluate_lhs_novomodelo(resolved, output_dir)

        assert lhs.is_empty()
        assert collected == []
