"""Tier-1 tests for the RHE stored-energy generic-constraint emitter.

Synthetic ``ConstraintRecord``/``ConstraintTerm``/``StageBounds``/
``EffectiveCadastro``/``DecompIdMap``/``OperativeStage`` only — no deck, no
``example/`` read, no ``import novomodelo``. Covers the absolute (``tipo_limite=1``)
MWh bound, the percentage (``tipo_limite=2``) useful-energy RHS, the reservoir
plant set (cascade, run-of-river exclusion, weekly-regulating ``"S"``
participation), the no-storage skip+WARNING, the single constraint per
record with its per_unit penalty, the coupled-cascade expression parameters,
and the negative-CM sign path.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.constraint_registers import (
    ConstraintRecord,
    ConstraintTerm,
    HeMeta,
    StageBounds,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    stage_level_volumes,
)
from novomodelo_bridge.decomp.converters.constraints import emit_rhe_generics
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage
from tests.conftest import make_decomp_case

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _stage(index: int, total_hours: float) -> OperativeStage:
    """A single-block stage carrying exactly *total_hours* of duration."""
    return OperativeStage(
        index=index,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 2, 1),
        season_id=0,
        block_hours=(total_hours,),
    )


def _case(calendar: list[OperativeStage]) -> DecompCase:
    return make_decomp_case(Path("unused"), calendar=calendar)


def _census(*records: ConstraintRecord):
    """A synthetic census whose generic slice is exactly *records*."""
    from novomodelo_bridge.decomp.constraint_registers import ConstraintCensus

    return ConstraintCensus(by_family={}, to_bounds=(), to_generic=tuple(records))


def _hydro_row(
    *,
    tipo_regulacao: str,
    a0: float = 100.0,
    canal_fuga_medio: float = 0.0,
    produtibilidade_especifica: float = 0.01,
    volume_minimo: float = 0.0,
    volume_maximo: float = 1000.0,
    volume_referencia: float = 500.0,
    codigo_usina_jusante: int = 0,
) -> dict[str, object]:
    """One synthetic ``hidr``-shaped row, extended with the productivity columns.

    A degenerate (flat) cota polynomial by default (``a0`` only, ``a1..a4 ==
    0``), no tailrace, no hydraulic loss — the plant's productivity then
    reduces to ``produtibilidade_especifica * a0`` for either the
    integrated (``"M"``/``"S"``) or point (``"D"``) productivity branch,
    since the head is constant everywhere.
    """
    row: dict[str, object] = {
        "tipo_regulacao": tipo_regulacao,
        "canal_fuga_medio": canal_fuga_medio,
        "volume_minimo": volume_minimo,
        "volume_maximo": volume_maximo,
        "volume_referencia": volume_referencia,
        "tipo_perda": 0,
        "perdas": 0.0,
        "produtibilidade_especifica": produtibilidade_especifica,
        "codigo_usina_jusante": codigo_usina_jusante,
        "a0_volume_cota": a0,
    }
    for i in range(1, 5):
        row[f"a{i}_volume_cota"] = 0.0
    return row


def _hidr_frame(rows: dict[int, dict[str, object]]) -> pd.DataFrame:
    """A synthetic ``hidr``-shaped frame, indexed by ``codigo_usina``.

    A row without a ``posto`` gets its own code, so no two plants share one.
    """
    rows = {
        code: {"posto": code, "nome_usina": f"PLANT {code}", **row}
        for code, row in rows.items()
    }
    df = pd.DataFrame(rows).T
    df.index.name = "codigo_usina"
    return df


#: The big-M slack penalty the tests pass for hard constraints.
_BIG_M = 50_000.0


def _he_record(
    *,
    constraint_id: int,
    ree_code: int,
    coefficient: float,
    bounds: dict[int, StageBounds],
    tipo_limite: int | None,
    valor_penalidade: float | None,
    tipo_penalidade: int | None = 1,
) -> ConstraintRecord:
    return ConstraintRecord(
        family="HE",
        constraint_id=constraint_id,
        stage_start=min(bounds),
        stage_end=max(bounds),
        terms=(
            ConstraintTerm(code=ree_code, coefficient=coefficient, variable="energy"),
        ),
        bounds=bounds,
        per_block=False,
        tipo_limite=tipo_limite,
        he_meta=HeMeta(
            valor_penalidade=valor_penalidade, tipo_penalidade=tipo_penalidade
        ),
    )


def _single_reservoir(
    tipo_regulacao: str = "M", n_stages: int = 1
) -> tuple[DecompIdMap, EffectiveCadastro]:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5,))
    effective = EffectiveCadastro(
        base=_hidr_frame({5: _hydro_row(tipo_regulacao=tipo_regulacao)}),
        n_stages=n_stages,
        stage_varying={},
    )
    return id_map, effective


# ---------------------------------------------------------------------------
# Single-REE, single monthly reservoir, tipo_limite=1 (absolute)
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_absolute_limit_becomes_mwh_bound() -> None:
    id_map, effective = _single_reservoir()
    record = _he_record(
        constraint_id=100,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    [constraint] = result.constraints
    assert constraint["name"] == "RHE_100"
    assert constraint["expression"] == "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
    assert set(constraint) == {"id", "name", "description", "expression", "slack"}
    assert constraint["slack"] == {
        "enabled": True,
        "penalty": 250.0,
        "penalty_basis": "per_unit",
    }
    assert result.per_stage_parameters == {}
    assert result.expression_parameters == {}

    rows = result.bounds.to_pylist()
    assert len(rows) == 1
    # 50 MWmes (stage-average MW) over a 730 h stage.
    assert rows[0]["bound_lower"] == pytest.approx(50.0 * 730.0)
    assert rows[0]["bound_upper"] is None
    assert rows[0]["block_id"] is None
    assert rows[0]["stage_id"] == 0


# ---------------------------------------------------------------------------
# Same record, tipo_limite=2 (percentage of the maximum useful stored energy)
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_percentage_rhs_is_the_maximum_useful_energy() -> None:
    id_map, effective = _single_reservoir()
    record = _he_record(
        constraint_id=101,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(20.0,), upper=(None,))},
        tipo_limite=2,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.constraints[0]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
        " >= @pct_rhe101 * @earm_max_mwh_h5"
    )
    # 20 % of novomodelo's maximum useful stored energy.
    assert result.per_stage_parameters == {"pct_rhe101": [pytest.approx(0.2)]}
    rows = result.bounds.to_pylist()
    assert rows[0]["bound_lower"] == 0.0
    assert rows[0]["bound_upper"] is None


# ---------------------------------------------------------------------------
# Reservoir plant set
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_two_reservoir_cascade() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 6))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                5: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=6),
                6: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=0),
            }
        ),
        n_stages=1,
        stage_varying={},
    )
    record = _he_record(
        constraint_id=102,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(10.0,), upper=(None,))},
        tipo_limite=2,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1, 6: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.constraints[0]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
        " + @rho_acum_mwh_h6 * hydro_useful_volume_final(6)"
        " >= @pct_rhe102 * (@earm_max_mwh_h5 + @earm_max_mwh_h6)"
    )


def test_emit_rhe_generics_run_of_river_excluded() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 7))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                5: _hydro_row(tipo_regulacao="M"),
                7: _hydro_row(tipo_regulacao="D"),
            }
        ),
        n_stages=1,
        stage_varying={},
    )
    record = _he_record(
        constraint_id=103,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1, 7: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.constraints[0]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
    )


def test_emit_rhe_generics_weekly_regulating_reservoir_participates() -> None:
    id_map, effective = _single_reservoir(tipo_regulacao="S")
    record = _he_record(
        constraint_id=105,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.constraints[0]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
    )


# ---------------------------------------------------------------------------
# No cadastred stored-energy reservoir -> skip + WARNING
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_no_storage_plants_skips_and_warns() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(7,))
    effective = EffectiveCadastro(
        base=_hidr_frame({7: _hydro_row(tipo_regulacao="D")}),
        n_stages=1,
        stage_varying={},
    )
    record = _he_record(
        constraint_id=104,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={7: 1},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is None
    warnings = [d for d in collected if d.severity is Severity.WARNING]
    assert len(warnings) == 1
    assert warnings[0].code == "decomp-rhe-no-storage-plants"
    assert warnings[0].table is not None
    assert warnings[0].table.rows == [[104, "1"]]


def test_emit_rhe_generics_unmapped_ree_skips_and_warns() -> None:
    """A REE with no members at all in ``hydro_to_ree`` is the other
    no-storage-plants path (never resolves to any participating code)."""
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",))
    effective = EffectiveCadastro(base=_hidr_frame({}), n_stages=1, stage_varying={})
    record = _he_record(
        constraint_id=105,
        ree_code=9,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is None
    warnings = [d for d in collected if d.severity is Severity.WARNING]
    assert len(warnings) == 1
    assert warnings[0].code == "decomp-rhe-no-storage-plants"


def test_emit_rhe_generics_lists_every_constraint_without_storage_once() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",))
    effective = EffectiveCadastro(base=_hidr_frame({}), n_stages=1, stage_varying={})
    records = [
        _he_record(
            constraint_id=constraint_id,
            ree_code=ree_code,
            coefficient=1.0,
            bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
            tipo_limite=1,
            valor_penalidade=250.0,
        )
        for constraint_id, ree_code in ((105, 9), (106, 8))
    ]

    with dx.collect() as collected:
        emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(*records),
            effective=effective,
            hydro_to_ree={},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    [diag] = collected
    assert diag.code == "decomp-rhe-no-storage-plants"
    assert diag.table is not None
    assert diag.table.rows == [[105, "9"], [106, "8"]]


# ---------------------------------------------------------------------------
# One constraint per record over its weekly and monthly stages
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_one_constraint_spans_weekly_and_monthly_stages() -> None:
    id_map, effective = _single_reservoir(n_stages=3)
    record = _he_record(
        constraint_id=106,
        ree_code=1,
        coefficient=1.0,
        bounds={
            0: StageBounds(lower=(50.0,), upper=(None,)),
            1: StageBounds(lower=(60.0,), upper=(None,)),
            2: StageBounds(lower=(None,), upper=(None,)),
        },
        tipo_limite=1,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 168.0), _stage(1, 730.0), _stage(2, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    [constraint] = result.constraints
    assert constraint["name"] == "RHE_106"
    rows = result.bounds.to_pylist()
    assert [(r["constraint_id"], r["stage_id"]) for r in rows] == [
        (constraint["id"], 0),
        (constraint["id"], 1),
    ]
    # Stage-average MW over each stage's own hours.
    assert [r["bound_lower"] for r in rows] == pytest.approx(
        [50.0 * 168.0, 60.0 * 730.0]
    )


def test_emit_rhe_generics_percentage_fraction_is_zero_off_the_record_stages() -> None:
    id_map, effective = _single_reservoir(n_stages=3)
    record = _he_record(
        constraint_id=110,
        ree_code=1,
        coefficient=1.0,
        bounds={1: StageBounds(lower=(30.0,), upper=(None,))},
        tipo_limite=2,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 168.0), _stage(1, 168.0), _stage(2, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.per_stage_parameters == {"pct_rhe110": pytest.approx([0.0, 0.3, 0.0])}
    assert [r["stage_id"] for r in result.bounds.to_pylist()] == [1]


# ---------------------------------------------------------------------------
# Negative CM sign on the second REE term -> subtraction join
# ---------------------------------------------------------------------------


def test_emit_rhe_generics_negative_cm_sign_subtracts() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 6))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                5: _hydro_row(tipo_regulacao="M"),
                6: _hydro_row(tipo_regulacao="M"),
            }
        ),
        n_stages=1,
        stage_varying={},
    )
    record = ConstraintRecord(
        family="HE",
        constraint_id=107,
        stage_start=0,
        stage_end=0,
        terms=(
            ConstraintTerm(code=1, coefficient=1.0, variable="energy"),
            ConstraintTerm(code=2, coefficient=-1.0, variable="energy"),
        ),
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        per_block=False,
        tipo_limite=1,
        he_meta=HeMeta(valor_penalidade=250.0, tipo_penalidade=1),
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={5: 1, 6: 2},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.constraints[0]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
        " - @rho_acum_mwh_h6 * hydro_useful_volume_final(6)"
    )


# ---------------------------------------------------------------------------
# Additional coverage: default-penalty and unknown-tipo_limite fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("big_m", "rendered"),
    [
        pytest.param(7047612.5, "7.04761e+06", id="deficit-8291.25"),
        pytest.param(8500050.0, "8.50005e+06", id="deficit-10000"),
    ],
)
@pytest.mark.parametrize(
    ("valor_penalidade", "declared"),
    [
        pytest.param(None, "missing", id="missing"),
        pytest.param(0.0, "0", id="zero"),
        pytest.param(-5.0, "-5", id="negative"),
    ],
)
@pytest.mark.parametrize(
    "tipo_penalidade",
    [
        pytest.param(0, id="flag-0"),
        pytest.param(None, id="flag-blank"),
        pytest.param(1, id="flag-1"),
    ],
)
def test_emit_rhe_generics_without_a_positive_penalty_is_priced_at_big_m_whatever_the_violation_flag(
    valor_penalidade: float | None,
    declared: str,
    big_m: float,
    rendered: str,
    tipo_penalidade: int | None,
) -> None:
    id_map, effective = _single_reservoir()
    record = _he_record(
        constraint_id=108,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=valor_penalidade,
        tipo_penalidade=tipo_penalidade,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={5: 1},
            ez_fractions={},
            big_m=big_m,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is not None
    assert result.constraints[0]["slack"] == {
        "enabled": True,
        "penalty": big_m,
        "penalty_basis": "per_unit",
    }
    warnings = [d for d in collected if d.severity is Severity.WARNING]
    assert len(warnings) == 1
    assert warnings[0].code == "decomp-rhe-default-penalty"
    assert warnings[0].category == "Special constraints"
    assert warnings[0].table is not None
    assert warnings[0].table.rows == [[108, declared, rendered]]
    assert rendered in warnings[0].summary


@pytest.mark.parametrize(
    "tipo_penalidade",
    [
        pytest.param(0, id="flag-0"),
        pytest.param(None, id="flag-blank"),
        pytest.param(1, id="flag-1"),
    ],
)
def test_emit_rhe_generics_positive_penalty_is_kept_whatever_the_violation_flag(
    tipo_penalidade: int | None,
) -> None:
    id_map, effective = _single_reservoir()
    record = _he_record(
        constraint_id=109,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=1,
        valor_penalidade=250.0,
        tipo_penalidade=tipo_penalidade,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={5: 1},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is not None
    assert result.constraints[0]["slack"] == {
        "enabled": True,
        "penalty": 250.0,
        "penalty_basis": "per_unit",
    }
    assert not [d for d in collected if d.code == "decomp-rhe-default-penalty"]


def test_emit_rhe_generics_record_without_he_meta_is_priced_at_big_m_silently() -> None:
    id_map, effective = _single_reservoir()
    record = ConstraintRecord(
        family="HE",
        constraint_id=114,
        stage_start=0,
        stage_end=0,
        terms=(ConstraintTerm(code=1, coefficient=1.0, variable="energy"),),
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        per_block=False,
        tipo_limite=1,
        he_meta=None,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={5: 1},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is not None
    assert result.constraints[0]["slack"] == {
        "enabled": True,
        "penalty": _BIG_M,
        "penalty_basis": "per_unit",
    }
    assert not [d for d in collected if d.code == "decomp-rhe-default-penalty"]


def test_emit_rhe_generics_unknown_tipo_limite_treated_as_absolute_and_warns() -> None:
    id_map, effective = _single_reservoir()
    record = _he_record(
        constraint_id=109,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(50.0,), upper=(None,))},
        tipo_limite=3,
        valor_penalidade=250.0,
    )

    with dx.collect() as collected:
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={5: 1},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is not None
    rows = result.bounds.to_pylist()
    assert rows[0]["bound_lower"] == pytest.approx(50.0 * 730.0)
    assert rows[0]["bound_upper"] is None
    warnings = [d for d in collected if d.severity is Severity.WARNING]
    assert len(warnings) == 1
    assert warnings[0].code == "decomp-rhe-unknown-tipo-limite"
    assert warnings[0].table is not None
    assert warnings[0].table.rows == [[109, 3]]


def test_emit_rhe_generics_empty_census_returns_none() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",))
    effective = EffectiveCadastro(base=_hidr_frame({}), n_stages=1, stage_varying={})

    with dx.collect():
        result = emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(),
            effective=effective,
            hydro_to_ree={},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    assert result is None


def _coupled_cascade() -> tuple[DecompIdMap, EffectiveCadastro, dict[int, int]]:
    """REE 1 (UP -> CUT) drains into REE 2 (DOWN); SIDE in REE 1 drains into DOWN.

    UP and CUT carry ``EZ`` records (:data:`_COUPLED_EZ`); SIDE does not, so
    its cascade is not cut.
    """
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2, 5, 7))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                1: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=2),
                2: _hydro_row(
                    tipo_regulacao="M", codigo_usina_jusante=5, volume_maximo=2000.0
                ),
                5: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=0),
                7: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=5),
            }
        ),
        n_stages=1,
        stage_varying={},
    )
    return id_map, effective, {1: 1, 2: 1, 5: 2, 7: 1}


_COUPLED_EZ = {1: 0.5, 2: 1.0}


def _emit_coupled(
    tipo_limite: int, limite: float = 10.0, ez_fractions: dict[int, float] | None = None
) -> tuple[dict[str, dict], dict[str, str]]:
    id_map, effective, hydro_to_ree = _coupled_cascade()
    records = [
        _he_record(
            constraint_id=200 + ree_code,
            ree_code=ree_code,
            coefficient=1.0,
            bounds={0: StageBounds(lower=(limite,), upper=(None,))},
            tipo_limite=tipo_limite,
            valor_penalidade=250.0,
        )
        for ree_code in (1, 2)
    ]
    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(*records),
        effective=effective,
        hydro_to_ree=hydro_to_ree,
        ez_fractions=_COUPLED_EZ if ez_fractions is None else ez_fractions,
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )
    assert result is not None
    by_name = {c["name"]: c for c in result.constraints}
    return by_name, result.expression_parameters


def test_emit_rhe_generics_coupled_own_ree_stops_at_the_cut() -> None:
    by_name, params = _emit_coupled(tipo_limite=1)

    assert by_name["RHE_201"]["expression"] == (
        "@rho_chain_mwh_h1 * hydro_useful_volume_final(1)"
        " + @rho_eq_mwh_h2 * hydro_useful_volume_final(2)"
        " + @rho_acum_mwh_h7 * hydro_useful_volume_final(7)"
    )
    assert params["rho_chain_mwh_h1"] == "@rho_eq_mwh_h1 + @rho_eq_mwh_h2"


def test_emit_rhe_generics_reservoir_without_ez_is_not_cut() -> None:
    by_name, _ = _emit_coupled(tipo_limite=1)

    assert "hydro_useful_volume_final(7)" not in by_name["RHE_202"]["expression"]


def test_emit_rhe_generics_coupled_downstream_ree_counts_the_cut_reservoirs() -> None:
    by_name, _ = _emit_coupled(tipo_limite=1)

    assert by_name["RHE_202"]["expression"] == (
        "@rho_acum_mwh_h5 * hydro_useful_volume_final(1)"
        " + @rho_acum_mwh_h5 * hydro_useful_volume_final(2)"
        " + @rho_acum_mwh_h5 * hydro_useful_volume_final(5)"
    )


def test_emit_rhe_generics_coupled_maximum_scales_the_useful_range_by_ez() -> None:
    by_name, params = _emit_coupled(tipo_limite=2)

    assert by_name["RHE_202"]["expression"].split(" >= ")[1] == (
        "@pct_rhe202 * (@earm_max_ez_mwh_h1 + @earm_max_ez_mwh_h2 + @earm_max_mwh_h5)"
    )
    assert params["earm_max_ez_mwh_h1"] == (
        "0.5 * (@max_storage_h1 - @min_storage_h1) * @rho_acum_mwh_h5"
    )
    assert params["earm_max_ez_mwh_h2"] == (
        "(@max_storage_h2 - @min_storage_h2) * @rho_acum_mwh_h5"
    )
    assert params["earm_max_chain_mwh_h1"] == (
        "(@max_storage_h1 - @min_storage_h1) * @rho_chain_mwh_h1"
    )


def test_emit_rhe_generics_zero_ez_gives_the_downstream_ree_no_share() -> None:
    by_name, _ = _emit_coupled(tipo_limite=1, ez_fractions={1: 0.0, 2: 1.0})

    assert "hydro_useful_volume_final(1)" not in by_name["RHE_202"]["expression"]
    assert by_name["RHE_201"]["expression"].startswith(
        "@rho_chain_mwh_h1 * hydro_useful_volume_final(1)"
    )


def test_emit_rhe_generics_coupling_is_reported() -> None:
    with dx.collect() as collected:
        _emit_coupled(tipo_limite=1)

    [diag] = [d for d in collected if d.code == "decomp-rhe-ree-hydraulic-coupling"]
    assert diag.severity is Severity.INFO
    assert diag.table is not None
    assert diag.table.rows == [
        [1, "PLANT 1", 1, 2, "50", 2, 5],
        [2, "PLANT 2", 1, 2, "100", 2, 5],
    ]


def test_emit_rhe_generics_ez_cap_below_the_floor_warns() -> None:
    # UP's capped share stores 0.5 * 1000 hm³ * (1e6 / 3600) MWh/hm³ ≈ 138,889
    # MWh in REE 2, below a 500 MWmes floor over 730 h (365,000 MWh).
    with dx.collect() as collected:
        _emit_coupled(tipo_limite=1, limite=500.0)

    warned = [d for d in collected if d.code == "decomp-rhe-ez-cap-unmodeled"]
    assert len(warned) == 1
    assert warned[0].table is not None
    assert warned[0].table.rows == [[202, "0"]]


def test_emit_rhe_generics_ez_cap_above_the_floor_is_silent() -> None:
    # 10% of REE 2's maximum (UP's cap + CUT + DOWN ≈ 972,222 MWh) stays below
    # UP's capped share (≈ 138,889 MWh), so the cap cannot bind.
    with dx.collect() as collected:
        _emit_coupled(tipo_limite=2, limite=10.0)

    assert not [d for d in collected if d.code == "decomp-rhe-ez-cap-unmodeled"]


def test_emit_rhe_generics_energy_link_through_a_plant_outside_the_configuration() -> (
    None
):
    # UP's AC JUSENA names AGG, outside the configuration, whose water reaches
    # DOWN; UP's chain is UP + AGG + DOWN's own cascade.
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 5))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                1: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=5),
                9: _hydro_row(
                    tipo_regulacao="D",
                    codigo_usina_jusante=5,
                    produtibilidade_especifica=0.02,
                ),
                5: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=0),
            }
        ),
        n_stages=1,
        stage_varying={},
        energy_links={1: (9,)},
    )
    record = _he_record(
        constraint_id=300,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(10.0,), upper=(None,))},
        tipo_limite=2,
        valor_penalidade=250.0,
    )

    result = emit_rhe_generics(
        _case([_stage(0, 730.0)]),
        id_map,
        census=_census(record),
        effective=effective,
        hydro_to_ree={1: 1, 5: 1},
        ez_fractions={},
        big_m=_BIG_M,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert result is not None
    assert result.expression_parameters["rho_chain_mwh_h1"] == (
        "@rho_eq_mwh_h1 + @rho_eq_mwh_plant9 + @rho_acum_mwh_h5"
    )
    # AGG's ρ = 0.02 × 100 m head = 2 MW/(m³/s), in MWh/hm³ (× 1e6 / 3600).
    assert result.per_stage_parameters["rho_eq_mwh_plant9"] == [
        pytest.approx(2.0 * 1e6 / 3600.0)
    ]


def test_emit_rhe_generics_energy_chain_that_loops_back_is_reported_once() -> None:
    # UP's AC JUSENA names AGG, outside the configuration, whose water returns
    # to UP: the chain ends at AGG.
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 5))
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                1: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=5),
                9: _hydro_row(tipo_regulacao="D", codigo_usina_jusante=1),
                5: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=0),
            }
        ),
        n_stages=1,
        stage_varying={},
        energy_links={1: (9,)},
    )
    record = _he_record(
        constraint_id=300,
        ree_code=1,
        coefficient=1.0,
        bounds={0: StageBounds(lower=(10.0,), upper=(None,))},
        tipo_limite=2,
        valor_penalidade=250.0,
    )

    with dx.collect() as collected:
        emit_rhe_generics(
            _case([_stage(0, 730.0)]),
            id_map,
            census=_census(record),
            effective=effective,
            hydro_to_ree={1: 1, 5: 1},
            ez_fractions={},
            big_m=_BIG_M,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )

    [loop] = [d for d in collected if d.code == "decomp-energy-chain-loop"]
    assert loop.table is not None
    assert [(row[0], row[2], row[3]) for row in loop.table.rows] == [(1, 1, 9)]
