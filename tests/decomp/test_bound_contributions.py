"""Tier-1 tests for the contribution-native bound converters.

Synthetic ``_StubDadger``/``EffectiveCadastro``/``ConstraintCensus``/
``OperativeStage`` fixtures only — no deck, no ``example/`` read, no
``import novomodelo`` (mirrors ``test_single_term_bounds.py``'s fixture
style). Covers:

- ``convert_hydro_bounds``/``convert_storage_bounds`` return
  ``list[BoundContribution]``; ``convert_thermal_bounds`` returns a
  ``ThermalBounds`` pair (contributions + cost side-table) — no converter
  returns a ``pa.Table`` bound table.
- ``RQ``/``UH`` outflow floors are stage-level (``block_id = None``): the
  ``RQ`` register carries one percentage per stage, and a stage past its
  columns reads the manual's 80 % default. The replace-vs-intersect discipline (A.1/A.3) applies to the
  thermal ``CT`` axis: a block-uniform stage contributes one base
  contribution, a non-uniform stage per-block contributions only, never
  both.
- an RQ minimum-outflow contribution and an RHQ ``QDEF`` outflow
  contribution on the same ``(hydro, stage, block)`` cell intersect to one
  row via ``bounds_accumulator.resolve``.
- ``network.pumping_station_codes`` and ``convert_pumping_stations``
  agree on every ``UE`` row's id (single authority).
- a small uniform / no-override synthetic deck resolves to the exact
  expected row set, including a cell fanning two axes (outflow + storage)
  from two different contributors into one row.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.decomp.bounds_accumulator import (
    HYDRO_BOUNDS_SCHEMA,
    BoundContribution,
    build_bound_tables,
    resolve,
)
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.constraint_registers import (
    ConstraintCensus,
    ConstraintRecord,
    ConstraintTerm,
    StageBounds,
)
from novomodelo_bridge.decomp.converters.bounds import (
    convert_filling_bottom_outflows,
    convert_filling_rates,
    convert_hydro_bounds,
    convert_storage_bounds,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    stage_level_volumes,
)
from novomodelo_bridge.decomp.converters.network import (
    convert_pumping_stations,
    pumping_station_codes,
)
from novomodelo_bridge.decomp.converters.single_term_bounds import (
    single_term_bound_contributions,
)
from novomodelo_bridge.decomp.converters.thermal import (
    ThermalBounds,
    convert_thermal_bounds,
)
from novomodelo_bridge.decomp.filling import (
    DeckFilling,
    FillingPlant,
    NonFillingPlant,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.pipeline import (
    _attach_side_axes,
    _rejoin_thermal_cost,
    _row_group_contributions,
)
from novomodelo_bridge.decomp.temporal import OperativeStage
from tests.conftest import make_decomp_case


class _StubDadger:
    """Minimal ``Dadger``-shaped stub keying record accessors by dataframe
    (mirrors ``test_decomp_rq_bounds.py``/``test_decomp_idecomp112.py``)."""

    def __init__(self, **frames: pd.DataFrame) -> None:
        self._frames = frames

    def __getattr__(self, name: str):
        if name in self._frames:
            frame = self._frames[name]
            return lambda df=False, **kwargs: frame
        raise AttributeError(name)

    # Explicit because __getattr__ is invisible to the _UeRegisters Protocol.
    def ue(self, df: bool = False, **kwargs: object) -> pd.DataFrame:
        return self.__getattr__("ue")(df=df, **kwargs)


def _stage(index: int, block_hours: tuple[float, ...]) -> OperativeStage:
    return OperativeStage(
        index=index,
        start_date=date(2026, 7, 4),
        end_date=date(2026, 7, 11),
        season_id=6,
        block_hours=block_hours,
    )


def _hidr_frame(code: int, **columns: float) -> pd.DataFrame:
    df = pd.DataFrame({code: columns}).T
    df.index.name = "codigo_usina"
    return df


def _effective(hidr: pd.DataFrame, n_stages: int = 1) -> EffectiveCadastro:
    return EffectiveCadastro(base=hidr, n_stages=n_stages, stage_varying={})


def _case(dadger: _StubDadger, calendar: list[OperativeStage]) -> DecompCase:
    return make_decomp_case(Path("unused"), dadger=dadger, calendar=calendar)


def _rq_dadger(pct_stages: list[float], *, code: int = 1, ree: int = 1) -> _StubDadger:
    # ``pct_stages[k]`` is the RQ percentage for stage ``k`` (``vazao_{k+1}``).
    uh = pd.DataFrame(
        [
            {
                "codigo_usina": code,
                "codigo_ree": ree,
                "volume_inicial": 50.0,
                "vazao_defluente_minima": None,
            }
        ]
    )
    rq_row: dict[str, object] = {"codigo_ree": ree}
    for i, value in enumerate(pct_stages, start=1):
        rq_row[f"vazao_{i}"] = value
    return _StubDadger(uh=uh, rq=pd.DataFrame([rq_row]))


def _ct_dadger(
    disp_blocks: list[float],
    inflex_blocks: list[float],
    *,
    code: int = 1,
    cvu: float | Sequence[float] = 10.0,
) -> _StubDadger:
    row: dict[str, object] = {
        "codigo_usina": code,
        "estagio": 1,
        "nome_usina": "T1",
        "codigo_submercado": 1,
    }
    for i, value in enumerate(disp_blocks, start=1):
        row[f"disponibilidade_{i}"] = value
    for i, value in enumerate(inflex_blocks, start=1):
        row[f"inflexibilidade_{i}"] = value
    cvu_blocks = list(cvu) if isinstance(cvu, Sequence) else [cvu] * len(disp_blocks)
    for i, value in enumerate(cvu_blocks, start=1):
        row[f"cvu_{i}"] = value
    return _StubDadger(ct=pd.DataFrame([row]))


class TestContributionNativeReturnTypes:
    """No converter returns a ``pa.Table`` bound table."""

    def test_convert_hydro_bounds_returns_contribution_list(self) -> None:
        calendar = [_stage(0, (10.0,))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = _effective(_hidr_frame(1, vazao_minima_historica=40.0))

        contributions = convert_hydro_bounds(
            _case(_rq_dadger([50.0]), calendar), id_map, effective=effective
        )

        assert isinstance(contributions, list)
        assert all(isinstance(c, BoundContribution) for c in contributions)

    def test_convert_storage_bounds_returns_contribution_list(self) -> None:
        calendar = [_stage(0, (10.0,))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = EffectiveCadastro(
            base=_hidr_frame(1, volume_minimo=20.0, volume_maximo=100.0),
            n_stages=1,
            stage_varying={(1, "volume_maximo"): (250.0,)},
        )

        contributions = convert_storage_bounds(
            _case(_StubDadger(), calendar),
            id_map,
            effective=effective,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

        assert isinstance(contributions, list)
        assert all(isinstance(c, BoundContribution) for c in contributions)
        assert all(c.axis == "storage" and c.block_id is None for c in contributions)

    def test_convert_thermal_bounds_returns_contributions_plus_cost_table(
        self,
    ) -> None:
        calendar = [_stage(0, (10.0, 20.0))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1,))

        bounds = convert_thermal_bounds(
            _case(_ct_dadger([100.0, 100.0], [0.0, 0.0]), calendar), id_map
        )

        assert isinstance(bounds, ThermalBounds)
        assert isinstance(bounds.generation, list)
        assert all(isinstance(c, BoundContribution) for c in bounds.generation)
        assert bounds.cost.column_names == [
            "thermal_id",
            "stage_id",
            "block_id",
            "cost_per_mwh",
        ]


class TestReplaceVsIntersectDiscipline:
    """``RQ``/``UH`` outflow floors are stage-level (``block_id = None``);
    ``RQ`` carries one percentage per stage. Thermal (``CT``) is per-block,
    so a non-uniform CT stage contributes per-block-only (A.1/A.3's critical
    trap for the thermal axis)."""

    def test_hydro_rq_single_stage_emits_stage_level_contribution(self) -> None:
        calendar = [_stage(0, (10.0, 10.0))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = _effective(_hidr_frame(1, vazao_minima_historica=40.0))

        contributions = convert_hydro_bounds(
            _case(_rq_dadger([50.0]), calendar), id_map, effective=effective
        )

        assert len(contributions) == 1
        contribution = contributions[0]
        assert contribution.block_id is None
        assert contribution.axis == "outflow"
        assert contribution.lower == pytest.approx(20.0)  # 50% of 40 m3/s
        assert contribution.upper is None

    def test_hydro_rq_columns_are_per_stage(self) -> None:
        # Two RQ columns (100, 0) over a two-stage calendar map to two stages:
        # stage 0 gets 100% (40 m3/s, one stage-level row), stage 1 gets 0%
        # (dropped by the non-positive gate).
        calendar = [_stage(0, (10.0, 20.0)), _stage(1, (10.0, 20.0))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = _effective(_hidr_frame(1, vazao_minima_historica=40.0), n_stages=2)

        contributions = convert_hydro_bounds(
            _case(_rq_dadger([100.0, 0.0]), calendar), id_map, effective=effective
        )

        assert len(contributions) == 1
        contribution = contributions[0]
        assert contribution.stage_id == 0
        assert contribution.block_id is None
        assert contribution.axis == "outflow"
        assert contribution.lower == pytest.approx(40.0)

    def test_hydro_rq_stage_past_the_record_reads_the_80_percent_default(
        self,
    ) -> None:
        # One RQ column (50) over a two-stage calendar: stage 0 uses the
        # declared 50%, stage 1 (past the register's columns) reads the
        # manual's 80 % default — both stage-level.
        calendar = [_stage(0, (168.0,)), _stage(1, (168.0,))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = _effective(_hidr_frame(1, vazao_minima_historica=40.0), n_stages=2)

        contributions = convert_hydro_bounds(
            _case(_rq_dadger([50.0]), calendar), id_map, effective=effective
        )

        assert len(contributions) == 2
        assert all(c.block_id is None and c.axis == "outflow" for c in contributions)
        by_stage = {c.stage_id: c.lower for c in contributions}
        assert by_stage == {0: pytest.approx(20.0), 1: pytest.approx(32.0)}

    def test_thermal_uniform_stage_emits_single_base_contribution(self) -> None:
        calendar = [_stage(0, (10.0, 20.0))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1,))

        bounds = convert_thermal_bounds(
            _case(_ct_dadger([100.0, 100.0], [0.0, 0.0], cvu=10.0), calendar), id_map
        )

        assert len(bounds.generation) == 1
        contribution = bounds.generation[0]
        assert contribution.block_id is None
        assert contribution.axis == "generation"
        assert contribution.lower == 0.0
        assert contribution.upper == 100.0
        # Equal CVUs: the cost side-table holds the stage row alone.
        assert bounds.cost.num_rows == 1
        assert bounds.cost["cost_per_mwh"].to_pylist() == [10.0]

    def test_thermal_nonuniform_stage_emits_per_block_only_no_base(self) -> None:
        calendar = [_stage(0, (10.0, 20.0))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1,))

        bounds = convert_thermal_bounds(
            _case(_ct_dadger([100.0, 50.0], [0.0, 0.0], cvu=10.0), calendar), id_map
        )

        assert len(bounds.generation) == 2
        assert all(c.block_id is not None for c in bounds.generation)
        by_block = {c.block_id: c.upper for c in bounds.generation}
        assert by_block == {0: 100.0, 1: 50.0}
        # Equal CVUs: the cost side-table holds the stage row alone, whatever
        # the generation split.
        assert bounds.cost.num_rows == 1


class TestThermalBlockCost:
    """Per-block ``CT`` CVUs: a stage whose CVUs are not all exactly equal
    gets one cost row per block beside its hours-weighted stage row, decided
    apart from the generation split."""

    _CALENDAR = [_stage(0, (10.0, 20.0))]
    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1,))

    def _bounds(self, disp: list[float], cvu: float | Sequence[float]) -> ThermalBounds:
        return convert_thermal_bounds(
            _case(_ct_dadger(disp, [0.0, 0.0], cvu=cvu), self._CALENDAR),
            self._ID_MAP,
        )

    @staticmethod
    def _cost_rows(bounds: ThermalBounds) -> dict[tuple[int, int, int | None], float]:
        cost = bounds.cost.to_pylist()
        return {
            (row["thermal_id"], row["stage_id"], row["block_id"]): row["cost_per_mwh"]
            for row in cost
        }

    def test_differing_cvus_with_uniform_bounds_add_block_rows(self) -> None:
        bounds = self._bounds([100.0, 100.0], [10.0, 40.0])

        assert self._cost_rows(bounds) == {
            (1, 0, None): pytest.approx(30.0),
            (1, 0, 0): 10.0,
            (1, 0, 1): 40.0,
        }
        assert bounds.generation == self._bounds([100.0, 100.0], 10.0).generation

    def test_differing_cvus_with_per_block_bounds_add_block_rows(self) -> None:
        bounds = self._bounds([100.0, 50.0], [10.0, 40.0])

        assert self._cost_rows(bounds) == {
            (1, 0, None): pytest.approx(30.0),
            (1, 0, 0): 10.0,
            (1, 0, 1): 40.0,
        }
        assert bounds.generation == self._bounds([100.0, 50.0], 10.0).generation

    def test_exact_equality_is_the_block_row_boundary(self) -> None:
        nearly = self._bounds([100.0, 100.0], [10.0, math.nextafter(10.0, math.inf)])
        equal = self._bounds([100.0, 100.0], [10.0, 10.0])

        assert nearly.cost.num_rows == 3
        assert equal.cost.num_rows == 1

    def test_blank_cvu_is_a_zero_cost_block_row_not_null(self) -> None:
        bounds = self._bounds([100.0, 100.0], [float("nan"), 20.0])

        assert self._cost_rows(bounds) == {
            (1, 0, None): pytest.approx(400.0 / 30.0),
            (1, 0, 0): 0.0,
            (1, 0, 1): 20.0,
        }


class TestRejoinThermalCost:
    """``_rejoin_thermal_cost`` lands a stage's per-block cost rows on the
    resolved bound rows, whatever made the bounds block rows: non-uniform
    ``CT`` (origin 1), a per-block single-term ``RE`` over a uniform ``CT``
    stage (origin 2), or nothing, the bound staying a stage row (origin 3)."""

    _CALENDAR = [_stage(0, (10.0, 20.0))]
    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1,))

    def _rejoined(
        self, disp: list[float], extra: Sequence[BoundContribution] = ()
    ) -> pa.Table:
        bounds = convert_thermal_bounds(
            _case(_ct_dadger(disp, [0.0, 0.0], cvu=[10.0, 40.0]), self._CALENDAR),
            self._ID_MAP,
        )
        table = build_bound_tables(
            resolve([*bounds.generation, *extra], {0: 2})
        ).thermal
        return _rejoin_thermal_cost(table, bounds.cost)

    @staticmethod
    def _rows(
        table: pa.Table,
    ) -> dict[tuple[int, int, int | None], tuple[float | None, ...]]:
        return {
            (row["thermal_id"], row["stage_id"], row["block_id"]): (
                row["min_generation_mw"],
                row["max_generation_mw"],
                row["cost_per_mwh"],
            )
            for row in table.to_pylist()
        }

    def test_per_block_single_term_bound_on_uniform_ct_shares_the_block_rows(
        self,
    ) -> None:
        re_uppers = [
            BoundContribution(
                family="thermal",
                entity_id=1,
                stage_id=0,
                block_id=block,
                axis="generation",
                lower=None,
                upper=upper,
                contributor="RE_1",
            )
            for block, upper in ((0, 80.0), (1, 60.0))
        ]

        table = self._rejoined([100.0, 100.0], re_uppers)

        assert table.num_rows == 3
        assert self._rows(table) == {
            (1, 0, None): (None, None, 30.0),
            (1, 0, 0): (0.0, 80.0, 10.0),
            (1, 0, 1): (0.0, 60.0, 40.0),
        }

    def test_stage_only_bound_gets_cost_only_block_rows(self) -> None:
        table = self._rejoined([100.0, 100.0])

        assert table.num_rows == 3
        assert self._rows(table) == {
            (1, 0, None): (0.0, 100.0, 30.0),
            (1, 0, 0): (None, None, 10.0),
            (1, 0, 1): (None, None, 40.0),
        }

    def test_non_uniform_ct_bounds_share_the_block_rows(self) -> None:
        table = self._rejoined([100.0, 50.0])

        assert table.num_rows == 3
        assert self._rows(table) == {
            (1, 0, None): (None, None, 30.0),
            (1, 0, 0): (0.0, 100.0, 10.0),
            (1, 0, 1): (0.0, 50.0, 40.0),
        }


class TestCollisionIntersection:
    """An RQ minimum-outflow contribution and an RHQ ``QDEF`` outflow
    contribution on the same ``(hydro, stage, block)`` cell intersect to
    exactly one row with the max-lower value — no duplicate cell."""

    def test_collision_intersects(self) -> None:
        calendar = [_stage(0, (168.0,))]
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))
        effective = _effective(_hidr_frame(1, vazao_minima_historica=40.0))

        rq_contribs = convert_hydro_bounds(
            _case(_rq_dadger([50.0]), calendar), id_map, effective=effective
        )
        assert rq_contribs == [
            BoundContribution(
                family="hydro",
                entity_id=1,
                stage_id=0,
                block_id=None,
                axis="outflow",
                lower=20.0,
                upper=None,
                contributor="RQ",
            )
        ]

        qdef_record = ConstraintRecord(
            family="HQ",
            constraint_id=200,
            stage_start=0,
            stage_end=0,
            terms=(ConstraintTerm(code=1, coefficient=1.0, variable="QDEF"),),
            bounds={0: StageBounds(lower=(30.0,), upper=(None,))},
            per_block=True,
        )
        census = ConstraintCensus(
            by_family={"HQ": (qdef_record,)}, to_bounds=(qdef_record,)
        )
        rhq_contribs = single_term_bound_contributions(
            _case(_StubDadger(), calendar),
            id_map,
            census=census,
            effective=effective,
        )
        assert len(rhq_contribs) == 1

        rows = resolve([*rq_contribs, *rhq_contribs], {0: 1})

        assert len(rows) == 1
        row = rows[0]
        assert row.family == "hydro"
        assert row.entity_id == 1
        assert row.stage_id == 0
        assert row.block_id == 0
        assert row.axis == "outflow"
        assert row.lower == pytest.approx(30.0)  # max(20.0 RQ, 30.0 RHQ)
        assert row.upper is None

    def test_line_direct_axis_collision_intersects_to_min_upper(self) -> None:
        """A colliding pair on the ``line`` family's ``direct`` axis (now
        routed through the accumulator) intersects to the
        min-of-uppers -- an upper-only axis has no lower side to raise."""
        contribs = [
            BoundContribution(
                family="line",
                entity_id=0,
                stage_id=0,
                block_id=None,
                axis="direct",
                lower=None,
                upper=500.0,
                contributor="IA",
            ),
            BoundContribution(
                family="line",
                entity_id=0,
                stage_id=0,
                block_id=None,
                axis="direct",
                lower=None,
                upper=300.0,
                contributor="RE_12",
            ),
        ]

        rows = resolve(contribs, {0: 1})

        assert len(rows) == 1
        row = rows[0]
        assert row.family == "line"
        assert row.entity_id == 0
        assert row.stage_id == 0
        assert row.block_id is None
        assert row.axis == "direct"
        assert row.lower is None
        assert row.upper == pytest.approx(300.0)  # min(500.0, 300.0)


class TestRowGroupContributionsAsymmetricBaseOnlyColumn:
    """``hydro_unit_group`` bounds can carry one axis side that varies per
    block (``min_generation_mw``) alongside a sibling side that never does
    (``max_generation_mw`` -- a base-only ceiling). ``_row_group_contributions``
    must feed the base-only side into ``resolve()`` as its own base
    contribution so it folds onto every materialized block row, rather than
    being dropped along with the (block-varying) side's now-redundant base
    average."""

    def test_base_only_max_survives_onto_every_block_row(self) -> None:
        rows = [
            {
                "hydro_unit_group_id": 0,
                "stage_id": 0,
                "block_id": None,
                "min_turbined_m3s": None,
                "max_turbined_m3s": None,
                "min_generation_mw": 6300.0,
                "max_generation_mw": 7000.0,
            },
            {
                "hydro_unit_group_id": 0,
                "stage_id": 0,
                "block_id": 0,
                "min_turbined_m3s": None,
                "max_turbined_m3s": None,
                "min_generation_mw": 6503.0,
                "max_generation_mw": None,
            },
            {
                "hydro_unit_group_id": 0,
                "stage_id": 0,
                "block_id": 1,
                "min_turbined_m3s": None,
                "max_turbined_m3s": None,
                "min_generation_mw": 6139.0,
                "max_generation_mw": None,
            },
        ]

        contribs = _row_group_contributions(
            rows,
            family="hydro_unit_group",
            id_column="hydro_unit_group_id",
            axes=("turbined", "generation"),
            contributor="group_bounds",
        )

        resolved = resolve(contribs, {0: 2})
        generation_rows = {r.block_id: r for r in resolved if r.axis == "generation"}

        assert set(generation_rows) == {0, 1}
        assert all(row.block_id is not None for row in generation_rows.values())
        assert generation_rows[0].lower == pytest.approx(6503.0)
        assert generation_rows[0].upper == pytest.approx(7000.0)
        assert generation_rows[1].lower == pytest.approx(6139.0)
        assert generation_rows[1].upper == pytest.approx(7000.0)
        # turbined has no value on either the base or the block rows --
        # it must resolve to nothing, never a spurious empty row.
        assert not any(row.axis == "turbined" for row in resolved)


class TestWaterWithdrawalBaseOnlyAxis:
    """``("hydro", "water_withdrawal")`` is registered ``block_eligible =
    False`` — a hydro with a withdrawal value and no per-block
    bound on the same (hydro, stage) must resolve to exactly the base row,
    never a fabricated per-block row, even when the stage carries multiple
    blocks. A deck that declares no withdrawal at all must leave
    ``hydro_bounds`` untouched rather than resolving an empty contribution
    list."""

    def test_withdrawal_only_resolves_to_base_row_no_fabricated_blocks(
        self,
    ) -> None:
        contribs = [
            BoundContribution(
                family="hydro",
                entity_id=0,
                stage_id=0,
                block_id=None,
                axis="water_withdrawal",
                lower=12.5,
                upper=None,
                contributor="convert_irrigation_withdrawal",
            )
        ]

        rows = resolve(contribs, {0: 3})

        assert len(rows) == 1
        row = rows[0]
        assert row.family == "hydro"
        assert row.entity_id == 0
        assert row.stage_id == 0
        assert row.block_id is None
        assert row.axis == "water_withdrawal"
        assert row.lower == pytest.approx(12.5)
        assert row.upper is None


def _withdrawal(hydro_id: int, value: float) -> BoundContribution:
    return BoundContribution(
        family="hydro",
        entity_id=hydro_id,
        stage_id=0,
        block_id=None,
        axis="water_withdrawal",
        lower=value,
        upper=None,
        contributor="convert_irrigation_withdrawal",
    )


class TestSideAxisAttach:
    """A hydro axis outside ``HYDRO_BOUNDS_SCHEMA`` resolves in one pass and
    rides its own column onto ``hydro_bounds``; only an axis with rows adds
    a column."""

    _HYDRO_BOUNDS = pa.Table.from_pylist(
        [
            {"hydro_id": 1, "stage_id": 0, "block_id": None, "max_outflow_m3s": 100.0},
            {"hydro_id": 1, "stage_id": 0, "block_id": 0, "max_outflow_m3s": 90.0},
        ],
        schema=HYDRO_BOUNDS_SCHEMA,
    )

    def test_no_side_axis_contribution_leaves_the_hydro_bounds_unchanged(
        self,
    ) -> None:
        assert _attach_side_axes(self._HYDRO_BOUNDS, [], {0: 2}) is self._HYDRO_BOUNDS

    def test_a_side_axis_value_rides_its_own_column_onto_the_stage_row(self) -> None:
        attached = _attach_side_axes(self._HYDRO_BOUNDS, [_withdrawal(1, 2.5)], {0: 2})

        assert attached.column_names == [
            *HYDRO_BOUNDS_SCHEMA.names,
            "water_withdrawal_m3s",
        ]
        stage_row, block_row = attached.to_pylist()
        assert stage_row["block_id"] is None
        assert stage_row["water_withdrawal_m3s"] == pytest.approx(2.5)
        assert block_row["block_id"] == 0
        assert block_row["water_withdrawal_m3s"] is None
        assert (
            attached.drop_columns("water_withdrawal_m3s").to_pylist()
            == self._HYDRO_BOUNDS.to_pylist()
        )

    def test_a_side_axis_value_for_an_unbounded_plant_adds_its_stage_row(
        self,
    ) -> None:
        attached = _attach_side_axes(self._HYDRO_BOUNDS, [_withdrawal(2, 2.5)], {0: 2})

        added = [row for row in attached.to_pylist() if row["hydro_id"] == 2]
        assert len(added) == 1
        assert added[0]["stage_id"] == 0
        assert added[0]["block_id"] is None
        assert added[0]["water_withdrawal_m3s"] == pytest.approx(2.5)
        assert [added[0][name] for name in HYDRO_BOUNDS_SCHEMA.names[3:]] == [None] * (
            len(HYDRO_BOUNDS_SCHEMA.names) - 3
        )

    @pytest.mark.parametrize("axis", ["outflow", "storage"])
    def test_a_hydro_bounds_axis_is_refused_as_a_side_axis(self, axis: str) -> None:
        contribution = BoundContribution(
            family="hydro",
            entity_id=1,
            stage_id=0,
            block_id=None,
            axis=axis,
            lower=1.0,
            upper=None,
            contributor="test",
        )

        with pytest.raises(ValueError, match=axis):
            _attach_side_axes(self._HYDRO_BOUNDS, [contribution], {0: 2})

    def test_another_family_is_refused_as_a_side_axis(self) -> None:
        contribution = BoundContribution(
            family="thermal",
            entity_id=1,
            stage_id=0,
            block_id=None,
            axis="generation",
            lower=1.0,
            upper=None,
            contributor="test",
        )

        with pytest.raises(ValueError, match="thermal.*generation"):
            _attach_side_axes(self._HYDRO_BOUNDS, [contribution], {0: 2})


class TestFillingRates:
    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2, 6))

    @staticmethod
    def _plant(code: int, rates: tuple[float, ...]) -> FillingPlant:
        return FillingPlant(code, 0.0, 100.0, len(rates), rates, (0.0,) * len(rates))

    @staticmethod
    def _filling(*plants: FillingPlant) -> DeckFilling:
        return DeckFilling(
            n_stages=4, plants=plants, full=(), unconverted=(), unused_records=()
        )

    def test_each_filling_stage_contributes_its_vm_rate_as_written(self) -> None:
        filling = self._filling(
            self._plant(1, (50.0, 50.0)), self._plant(6, (20.0,) * 4)
        )

        contributions = convert_filling_rates(filling, self._ID_MAP)

        assert [(c.entity_id, c.stage_id, c.lower) for c in contributions] == [
            (1, 0, 50.0),
            (1, 1, 50.0),
            (6, 0, 20.0),
            (6, 1, 20.0),
            (6, 2, 20.0),
            (6, 3, 20.0),
        ]
        assert {
            (c.family, c.block_id, c.axis, c.upper, c.contributor)
            for c in contributions
        } == {("hydro", None, "filling", None, "VM")}

    def test_a_blank_or_missing_vm_position_contributes_a_zero_rate(self) -> None:
        contributions = convert_filling_rates(
            self._filling(self._plant(1, (0.0, 30.0))), self._ID_MAP
        )

        assert [(c.stage_id, c.lower) for c in contributions] == [(0, 0.0), (1, 30.0)]

    @pytest.mark.parametrize(
        "filling",
        [
            pytest.param(None, id="no-reader"),
            pytest.param(
                DeckFilling(
                    n_stages=4,
                    plants=(),
                    full=(NonFillingPlant(1, 120.0, 120.0, 0),),
                    unconverted=(NonFillingPlant(2, 10.0, 100.0, 2),),
                    unused_records=(),
                ),
                id="only-full-and-unconverted",
            ),
        ],
    )
    def test_no_filling_plant_contributes_no_rate(
        self, filling: DeckFilling | None
    ) -> None:
        contributions = convert_filling_rates(filling, self._ID_MAP)
        hydro_bounds = pa.Table.from_pylist(
            [{"hydro_id": 1, "stage_id": 0, "block_id": None, "max_outflow_m3s": 9.0}],
            schema=HYDRO_BOUNDS_SCHEMA,
        )

        assert contributions == []
        assert _attach_side_axes(hydro_bounds, contributions, {0: 2}) is hydro_bounds

    def test_the_filling_rate_rides_onto_the_stage_row_beside_the_withdrawal(
        self,
    ) -> None:
        hydro_bounds = pa.Table.from_pylist(
            [
                {
                    "hydro_id": 1,
                    "stage_id": 0,
                    "block_id": None,
                    "max_outflow_m3s": 9.0,
                },
                {"hydro_id": 1, "stage_id": 0, "block_id": 0, "max_outflow_m3s": 8.0},
            ],
            schema=HYDRO_BOUNDS_SCHEMA,
        )
        filling = convert_filling_rates(
            self._filling(self._plant(1, (40.0,))), self._ID_MAP
        )

        attached = _attach_side_axes(
            hydro_bounds, [_withdrawal(1, 2.5), *filling], {0: 2}
        )

        assert attached.column_names == [
            *HYDRO_BOUNDS_SCHEMA.names,
            "water_withdrawal_m3s",
            "filling_min_rate_m3s",
        ]
        stage_row, block_row = attached.to_pylist()
        assert stage_row["water_withdrawal_m3s"] == pytest.approx(2.5)
        assert stage_row["filling_min_rate_m3s"] == pytest.approx(40.0)
        assert block_row["water_withdrawal_m3s"] is None
        assert block_row["filling_min_rate_m3s"] is None


class TestFillingBottomOutflows:
    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2, 6))

    @staticmethod
    def _plant(code: int, bottom_outflows: tuple[float, ...]) -> FillingPlant:
        return FillingPlant(
            code,
            0.0,
            100.0,
            len(bottom_outflows),
            (50.0,) * len(bottom_outflows),
            bottom_outflows,
        )

    @staticmethod
    def _filling(*plants: FillingPlant) -> DeckFilling:
        return DeckFilling(
            n_stages=4, plants=plants, full=(), unconverted=(), unused_records=()
        )

    def test_each_filling_stage_with_a_df_value_contributes_an_outflow_floor(
        self,
    ) -> None:
        filling = self._filling(
            self._plant(6, (3.0, 3.0)), self._plant(1, (10.0, 0.0, 7.5))
        )

        contributions = convert_filling_bottom_outflows(filling, self._ID_MAP)

        assert [(c.entity_id, c.stage_id, c.lower) for c in contributions] == [
            (1, 0, 10.0),
            (1, 2, 7.5),
            (6, 0, 3.0),
            (6, 1, 3.0),
        ]
        assert {
            (c.family, c.block_id, c.axis, c.upper, c.contributor)
            for c in contributions
        } == {("hydro", None, "outflow", None, "DF")}

    def test_a_zero_or_blank_df_position_contributes_no_floor(self) -> None:
        filling = self._filling(
            self._plant(1, (0.0, 30.0)), self._plant(2, (0.0, 0.0, 0.0))
        )

        contributions = convert_filling_bottom_outflows(filling, self._ID_MAP)

        assert [(c.entity_id, c.stage_id, c.lower) for c in contributions] == [
            (1, 1, 30.0)
        ]

    @pytest.mark.parametrize(
        "filling",
        [
            pytest.param(None, id="no-reader"),
            pytest.param(
                DeckFilling(
                    n_stages=4,
                    plants=(),
                    full=(NonFillingPlant(1, 120.0, 120.0, 0),),
                    unconverted=(NonFillingPlant(2, 10.0, 100.0, 2),),
                    unused_records=(),
                ),
                id="only-full-and-unconverted",
            ),
        ],
    )
    def test_no_filling_plant_contributes_no_floor(
        self, filling: DeckFilling | None
    ) -> None:
        assert convert_filling_bottom_outflows(filling, self._ID_MAP) == []

    @pytest.mark.parametrize(
        ("uh_floor", "resolved"),
        [
            pytest.param(4.0, 10.0, id="df-higher"),
            pytest.param(15.0, 15.0, id="uh-higher"),
        ],
    )
    def test_a_df_floor_and_a_uh_floor_on_one_cell_resolve_to_the_higher(
        self, uh_floor: float, resolved: float
    ) -> None:
        df_floors = convert_filling_bottom_outflows(
            self._filling(self._plant(1, (10.0, 0.0))), self._ID_MAP
        )
        uh_floors = [
            BoundContribution(
                family="hydro",
                entity_id=1,
                stage_id=stage_id,
                block_id=None,
                axis="outflow",
                lower=uh_floor,
                upper=None,
                contributor="UH",
            )
            for stage_id in (0, 1)
        ]

        rows = resolve([*uh_floors, *df_floors], {0: 2, 1: 2})

        assert [(r.stage_id, r.block_id, r.lower) for r in rows] == [
            (0, None, resolved),
            (1, None, uh_floor),
        ]


class TestPumpingStationCodesSingleAuthority:
    """``pumping_station_codes`` and ``convert_pumping_stations``
    agree on every ``UE`` row's id."""

    def test_ids_agree_for_every_ue_row(self) -> None:
        ue = pd.DataFrame(
            [
                {
                    "codigo_usina": 30,
                    "codigo_usina_jusante": 1,
                    "codigo_usina_montante": 2,
                    "codigo_submercado": 1,
                    "nome_usina": "UE30",
                    "taxa_consumo": 0.1,
                    "vazao_minima_bombeavel": 0.0,
                    "vazao_maxima_bombeavel": 50.0,
                },
                {
                    "codigo_usina": 10,
                    "codigo_usina_jusante": 1,
                    "codigo_usina_montante": 2,
                    "codigo_submercado": 1,
                    "nome_usina": "UE10",
                    "taxa_consumo": 0.2,
                    "vazao_minima_bombeavel": 0.0,
                    "vazao_maxima_bombeavel": 80.0,
                },
            ]
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2))
        dadger = _StubDadger(ue=ue)

        assert pumping_station_codes(dadger) == frozenset({10, 30})

        doc = convert_pumping_stations(_case(dadger, [_stage(0, (10.0,))]), id_map)
        stations_by_name = {s["name"]: s for s in doc["pumping_stations"]}
        for name, code in (("UE30", 30), ("UE10", 10)):
            assert stations_by_name[name]["id"] == code


class TestByteIdenticalRegression:
    """A uniform / no-override synthetic deck resolves to exactly the
    expected row set — including one cell fanning two axes (outflow +
    storage) from two different contributors into one row, never a
    duplicate."""

    def test_uniform_no_override_deck_resolves_to_the_expected_rows(self) -> None:
        calendar = [_stage(0, (168.0,)), _stage(1, (168.0,))]
        id_map = DecompIdMap(
            bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,), thermal_codes=(1,)
        )
        hidr = _hidr_frame(
            1,
            vazao_minima_historica=40.0,
            volume_minimo=20.0,
            volume_maximo=100.0,
        )
        effective = EffectiveCadastro(
            base=hidr,
            n_stages=2,
            # Stage 1 (0-based) widens volume_maximo past the envelope
            # (100.0 -> the widened value becomes the new envelope ceiling,
            # per storage_envelope/effective_storage_range's own Rule A), so
            # the *earlier* stage 0 differs from the resulting envelope and
            # contributes an override; stage 1 equals it and contributes
            # nothing on its own for storage.
            stage_varying={(1, "volume_maximo"): (100.0, 250.0)},
        )

        hydro_contribs = [
            *convert_hydro_bounds(
                _case(_rq_dadger([50.0]), calendar), id_map, effective=effective
            ),
            *convert_storage_bounds(
                _case(_StubDadger(), calendar),
                id_map,
                effective=effective,
                stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
            ),
        ]
        thermal_bounds = convert_thermal_bounds(
            _case(_ct_dadger([100.0, 100.0], [0.0, 0.0], cvu=10.0), calendar), id_map
        )

        block_counts = {stage.index: len(stage.block_hours) for stage in calendar}
        tables = build_bound_tables(
            resolve([*hydro_contribs, *thermal_bounds.generation], block_counts)
        )

        hydro_rows = {
            (row["hydro_id"], row["stage_id"], row["block_id"]): row
            for row in tables.hydro.to_pylist()
        }
        assert set(hydro_rows) == {(1, 0, None), (1, 1, None)}
        # Stage 0: the RQ outflow contribution AND the storage override
        # (narrower than the widened envelope) fan into the SAME one row.
        stage0 = hydro_rows[(1, 0, None)]
        assert stage0["min_outflow_m3s"] == pytest.approx(20.0)
        assert stage0["min_storage_hm3"] == pytest.approx(20.0)
        assert stage0["max_storage_hm3"] == pytest.approx(100.0)
        # Stage 1: only the RQ outflow contribution (the 80 % default, past
        # the one declared column) — its own storage range now equals the
        # (widened) envelope, so it inherits it and contributes no storage row.
        stage1 = hydro_rows[(1, 1, None)]
        assert stage1["min_outflow_m3s"] == pytest.approx(32.0)
        assert stage1["min_storage_hm3"] is None
        assert stage1["max_storage_hm3"] is None

        thermal_rows = {
            (row["thermal_id"], row["stage_id"], row["block_id"]): row
            for row in tables.thermal.to_pylist()
        }
        assert set(thermal_rows) == {(1, 0, None), (1, 1, None)}
        for row in thermal_rows.values():
            assert row["min_generation_mw"] == 0.0
            assert row["max_generation_mw"] == 100.0

        assert thermal_bounds.cost.num_rows == 2
        assert thermal_bounds.cost["cost_per_mwh"].to_pylist() == [10.0, 10.0]
