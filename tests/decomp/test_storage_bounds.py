"""Tests for the DECOMP-side per-stage storage-bounds emitter.

Pins ``storage_envelope`` (the outer per-stage operating-range helper both
this emitter and the entity ``reservoir`` block share) and
``convert_storage_bounds`` (the sparse per-stage override emitter) against a
synthetic ``EffectiveCadastro`` — no real deck, no dadger.

Rule A (user-confirmed 2026-08-07): a stage's effective ``(volume_minimo,
volume_maximo)`` is compared to the plant's outer envelope
(``storage_envelope``), not to its pre-override base scalar. A stage equal
to the envelope emits no contribution and simply inherits it from the entity
``reservoir`` block; a stage that differs from the envelope — even by being
*narrower* than it — emits an override contribution.

``convert_storage_bounds`` returns ``list[BoundContribution]`` (the bounds
accumulator's contribution type) instead of a ``pa.Table`` — the accumulator,
not this emitter, fans contributions into the ``hydro_bounds`` parquet rows.
A run-of-river plant in ``stage_level_codes`` instead contributes a
``storage-lock`` at its reference volume at every stage; a reservoir there is
compared with the range its entity block declares (``declared_storage_range``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.decomp import bounds_accumulator
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.bounds import (
    convert_irrigation_withdrawal,
    convert_storage_bounds,
    convert_volume_espera_bounds,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    stage_level_volumes,
    storage_envelope,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage
from tests.conftest import make_decomp_case


def _hidr_frame() -> pd.DataFrame:
    df = pd.DataFrame({1: {"volume_minimo": 20.0, "volume_maximo": 100.0}}).T
    df.index.name = "codigo_usina"
    return df


@pytest.fixture
def effective() -> EffectiveCadastro:
    """Plant 1: flat ``volume_minimo``; ``volume_maximo`` raised at stage 2."""
    return EffectiveCadastro(
        base=_hidr_frame(),
        n_stages=3,
        stage_varying={(1, "volume_maximo"): (100.0, 100.0, 250.0)},
    )


@pytest.fixture
def id_map() -> DecompIdMap:
    return DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))


@pytest.fixture
def dormant_id_map() -> DecompIdMap:
    return DecompIdMap(
        bus_codes=(1,),
        bus_names=("SE",),
        hydro_codes=(1,),
        dormant_hydro_codes=(1,),
    )


@pytest.fixture
def calendar() -> list[OperativeStage]:
    """Three placeholder stages — only their count is used by the emitter."""
    return [
        OperativeStage(
            index=i,
            start_date=date(2026, 7, 4),
            end_date=date(2026, 7, 11),
            season_id=6,
            block_hours=(168.0,),
        )
        for i in range(3)
    ]


def _case(dadger: object, calendar: list[OperativeStage]) -> DecompCase:
    return make_decomp_case(Path("unused"), dadger=dadger, calendar=calendar)


def test_storage_envelope_returns_min_minimo_max_maximo(
    effective: EffectiveCadastro,
) -> None:
    assert storage_envelope(effective, 1) == (20.0, 250.0)


def test_convert_storage_bounds_emits_one_contribution_per_stage_that_differs(
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    """Stages 0-1 (ceiling 100.0) differ from the envelope (20.0, 250.0);
    stage 2 equals the envelope exactly and emits no contribution.
    """
    contributions = convert_storage_bounds(
        _case(None, calendar),
        id_map,
        effective=effective,
        stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
    )

    assert [c.stage_id for c in contributions] == [0, 1]
    for contribution in contributions:
        assert contribution.family == "hydro"
        assert contribution.entity_id == 1
        assert contribution.block_id is None
        assert contribution.axis == "storage"
        assert contribution.lower == 20.0
        assert contribution.upper == 100.0


def test_convert_storage_bounds_skips_a_dormant_plant(
    effective: EffectiveCadastro,
    dormant_id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    assert (
        convert_storage_bounds(
            _case(None, calendar),
            dormant_id_map,
            effective=effective,
            stage_volumes=stage_level_volumes(effective, dormant_id_map.hydro_codes),
        )
        == []
    )


def test_convert_storage_bounds_no_stage_varying_volumes_emits_no_contributions(
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    no_override = EffectiveCadastro(base=_hidr_frame(), n_stages=3, stage_varying={})
    contributions = convert_storage_bounds(
        _case(None, calendar),
        id_map,
        effective=no_override,
        stage_volumes=stage_level_volumes(no_override, id_map.hydro_codes),
    )
    assert contributions == []


# ---------------------------------------------------------------------------
# Plants in stage_level_codes — storage by regulation type
# ---------------------------------------------------------------------------

# 308 m at 400 hm³ and 312 m at 600 hm³, rising 1 m per 50 hm³.
_VOLUME_COTA = (300.0, 0.02, 0.0, 0.0, 0.0)
_VMIN, _VMAX = 400.0, 600.0
_VOL_REF = 600.0


def _plant_row(tipo_regulacao: str) -> dict[str, object]:
    row: dict[str, object] = {
        "nome_usina": f"PLANT_{tipo_regulacao}",
        "tipo_regulacao": tipo_regulacao,
        "volume_minimo": _VMIN,
        "volume_maximo": _VMAX,
        "volume_referencia": _VOL_REF,
    }
    for i, coefficient in enumerate(_VOLUME_COTA):
        row[f"a{i}_volume_cota"] = coefficient
        row[f"a{i}_cota_area"] = 0.0
    return row


def _stage_level_cadastro() -> EffectiveCadastro:
    """Plant 1: run-of-river in ``stage_level_codes``; plant 2: a reservoir
    outside it whose ``AC VOLMIN``/``VOLMAX`` range moves at stages 1 and 2."""
    base = pd.DataFrame({1: _plant_row("D"), 2: _plant_row("M")}).T
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=3,
        stage_varying={
            (2, "volume_minimo"): (400.0, 420.0, 400.0),
            (2, "volume_maximo"): (600.0, 600.0, 650.0),
        },
        stage_level_codes=frozenset({1}),
    )


_TWO_PLANT_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2))


def _stage_level_contributions(
    calendar: list[OperativeStage],
) -> list[bounds_accumulator.BoundContribution]:
    effective = _stage_level_cadastro()
    return convert_storage_bounds(
        _case(None, calendar),
        _TWO_PLANT_ID_MAP,
        effective=effective,
        stage_volumes=stage_level_volumes(effective, _TWO_PLANT_ID_MAP.hydro_codes),
    )


def test_a_selected_runofriver_plant_locks_storage_at_the_reference_volume(
    calendar: list[OperativeStage],
) -> None:
    hydro_id = _TWO_PLANT_ID_MAP.hydro_id(1)
    locks = [c for c in _stage_level_contributions(calendar) if c.entity_id == hydro_id]

    assert [c.stage_id for c in locks] == [0, 1, 2]
    for lock in locks:
        assert lock.family == "hydro"
        assert lock.contributor == "storage-lock"
        assert lock.axis == "storage"
        assert lock.block_id is None
        assert lock.lower == lock.upper == _VOL_REF


def test_stage_level_lock_resolves_to_a_pinned_storage_row_per_stage(
    calendar: list[OperativeStage],
) -> None:
    rows = bounds_accumulator.resolve(
        _stage_level_contributions(calendar), {stage.index: 1 for stage in calendar}
    )
    hydro = bounds_accumulator.build_bound_tables(rows).hydro.to_pylist()

    hydro_id = _TWO_PLANT_ID_MAP.hydro_id(1)
    pinned = {
        row["stage_id"]: (row["min_storage_hm3"], row["max_storage_hm3"])
        for row in hydro
        if row["hydro_id"] == hydro_id
    }
    assert sorted(pinned) == [0, 1, 2]
    for lower, upper in pinned.values():
        assert lower == pytest.approx(_VOL_REF, abs=0.1)
        assert upper == pytest.approx(_VOL_REF, abs=0.1)


def test_plant_outside_stage_level_codes_gets_no_storage_lock(
    calendar: list[OperativeStage],
) -> None:
    hydro_id = _TWO_PLANT_ID_MAP.hydro_id(2)
    others = [
        c for c in _stage_level_contributions(calendar) if c.entity_id == hydro_id
    ]

    assert [(c.stage_id, c.lower, c.upper, c.contributor) for c in others] == [
        (0, 400.0, 600.0, "storage-envelope"),
        (1, 420.0, 600.0, "storage-envelope"),
    ]


def test_storage_lock_is_reported_as_the_reference_volume() -> None:
    assert (
        bounds_accumulator.bound_source_label("storage-lock")
        == "reference volume (hidr.dat)"
    )


def _selected_reservoir(
    n_stages: int,
    *,
    volume_range: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    cotvol_m: float | None = None,
) -> EffectiveCadastro:
    """Plant 1: a reservoir in ``stage_level_codes``, its ``AC VOLMIN`` and
    ``AC VOLMAX`` per stage *volume_range*, its ``AC COTVOL`` cota *cotvol_m*
    at every stage."""
    base = pd.DataFrame({1: _plant_row("M")}).T
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=n_stages,
        stage_varying=(
            {}
            if volume_range is None
            else {
                (1, "volume_minimo"): volume_range[0],
                (1, "volume_maximo"): volume_range[1],
            }
        ),
        cota_polynomials=(
            {}
            if cotvol_m is None
            else {1: ((cotvol_m, 0.0, 0.0, 0.0, 0.0),) * n_stages}
        ),
        stage_level_codes=frozenset({1}),
    )


def _storage_rows(
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> list[tuple[int, float | None, float | None, str]]:
    """``(stage, lower, upper, contributor)`` of each storage contribution over
    the first ``effective.n_stages`` stages of *calendar*."""
    case = _case(None, calendar[: effective.n_stages])
    return [
        (c.stage_id, c.lower, c.upper, c.contributor)
        for c in convert_storage_bounds(
            case,
            id_map,
            effective=effective,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        )
    ]


def test_a_reservoir_held_at_one_level_needs_no_storage_row(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    levels = (650.0, 650.0, 650.0)
    effective = _selected_reservoir(3, volume_range=(levels, levels))

    assert _storage_rows(effective, id_map, calendar) == []


def test_a_reservoir_level_that_changes_is_held_stage_by_stage(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    levels = (450.0, 520.0)
    effective = _selected_reservoir(2, volume_range=(levels, levels))

    assert _storage_rows(effective, id_map, calendar) == [
        (0, 450.0, 450.0, "storage-envelope"),
        (1, 520.0, 520.0, "storage-envelope"),
    ]


def test_a_reservoir_with_only_a_cotvol_keeps_its_operating_storage_range(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    effective = _selected_reservoir(3, cotvol_m=307.0)
    rows = bounds_accumulator.resolve(
        convert_storage_bounds(
            _case(None, calendar),
            id_map,
            effective=effective,
            stage_volumes=stage_level_volumes(effective, id_map.hydro_codes),
        ),
        {stage.index: 1 for stage in calendar},
    )
    hydro = bounds_accumulator.build_bound_tables(rows).hydro.to_pylist()

    assert [
        (row["stage_id"], row["min_storage_hm3"], row["max_storage_hm3"])
        for row in hydro
    ] == [(0, 400.0, 600.0), (1, 400.0, 600.0), (2, 400.0, 600.0)]


def test_a_reservoir_stage_without_a_rule_keeps_its_operating_storage_range(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    effective = _selected_reservoir(
        3, volume_range=((420.0, 650.0, 400.0), (580.0, 650.0, 600.0))
    )

    assert _storage_rows(effective, id_map, calendar) == [
        (0, 420.0, 580.0, "storage-envelope"),
        (1, 650.0, 650.0, "storage-envelope"),
        (2, 400.0, 600.0, "storage-envelope"),
    ]


# ---------------------------------------------------------------------------
# VE (volume de espera) — flood-control hard max-storage ceiling
# ---------------------------------------------------------------------------


def _dadger_with_ve(rows: list[dict] | None):
    """Fake ``dadger`` exposing ``.ve(df=True)`` -> a VE frame (or ``None``)."""
    frame = None if rows is None else pd.DataFrame(rows)
    return SimpleNamespace(ve=lambda df=True: frame)


def test_ve_emits_percent_of_useful_upper_only(
    effective: EffectiveCadastro, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    # plant 1 envelope = (20, 250) per the fixtures (volume_maximo raised to 250
    # at stage 2), useful = 230. VE 50% at stage 0 -> ceiling 20 + 0.5*230 = 135.
    dadger = _dadger_with_ve(
        [{"codigo_usina": 1, "volume_1": 50.0, "volume_2": 100.0, "volume_3": None}]
    )
    contribs = convert_volume_espera_bounds(
        _case(dadger, calendar), id_map, effective=effective
    )
    # stage 0: 50% tightens (135 < 250) -> emitted; stage 1: 100% is a no-op
    # (ceiling == env_max); stage 2: blank reads 0% -> ceiling at env_min (20).
    assert [c.stage_id for c in contribs] == [0, 2]
    for c in contribs:
        assert (c.family, c.axis, c.entity_id, c.block_id) == (
            "hydro",
            "storage",
            1,
            None,
        )
        assert c.lower is None
        assert c.contributor == "VE"
    assert [c.upper for c in contribs] == [20.0 + 0.5 * 230.0, 20.0]


def _read_dadger(tmp_path: Path, line: str) -> Dadger:
    path = tmp_path / "dadger.rv0"
    path.write_text(f"{line}\n", encoding="latin-1")
    return Dadger.read(str(path))


def _ve_ceilings(
    dadger: Dadger,
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> dict[int, float | None]:
    contribs = convert_volume_espera_bounds(
        _case(dadger, calendar), id_map, effective=effective
    )
    for c in contribs:
        assert (c.family, c.axis, c.entity_id, c.block_id) == (
            "hydro",
            "storage",
            1,
            None,
        )
        assert c.lower is None
        assert c.contributor == "VE"
    return {c.stage_id: c.upper for c in contribs}


def test_ve_a_blank_stage_in_a_deck_record_reads_0_percent(
    tmp_path: Path,
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    dadger = _read_dadger(tmp_path, "VE    1   55.1       60.")
    got = _ve_ceilings(dadger, effective, id_map, calendar)
    assert got == pytest.approx({0: 146.73, 1: 20.0, 2: 158.0})


def test_ve_a_stage_past_a_deck_record_reads_0_percent(
    tmp_path: Path,
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    dadger = _read_dadger(tmp_path, "VE    1   55.1  58.")
    got = _ve_ceilings(dadger, effective, id_map, calendar)
    assert got == pytest.approx({0: 146.73, 1: 153.4, 2: 20.0})


def test_ve_full_percent_is_noop(
    effective: EffectiveCadastro, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    dadger = _dadger_with_ve(
        [{"codigo_usina": 1, "volume_1": 100.0, "volume_2": 100.0, "volume_3": 100.0}]
    )
    assert (
        convert_volume_espera_bounds(
            _case(dadger, calendar), id_map, effective=effective
        )
        == []
    )


def test_ve_absent_register_returns_empty(
    effective: EffectiveCadastro, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    assert (
        convert_volume_espera_bounds(
            _case(_dadger_with_ve(None), calendar), id_map, effective=effective
        )
        == []
    )


def test_ve_unoperated_plant_skipped(
    effective: EffectiveCadastro, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    # plant 999 is not in id_map.hydro_codes -> contributes nothing.
    dadger = _dadger_with_ve([{"codigo_usina": 999, "volume_1": 30.0}])
    assert (
        convert_volume_espera_bounds(
            _case(dadger, calendar), id_map, effective=effective
        )
        == []
    )


def test_ve_dormant_plant_skipped(
    effective: EffectiveCadastro,
    dormant_id_map: DecompIdMap,
    calendar: list[OperativeStage],
) -> None:
    dadger = _dadger_with_ve([{"codigo_usina": 1, "volume_1": 30.0}])
    assert (
        convert_volume_espera_bounds(
            _case(dadger, calendar), dormant_id_map, effective=effective
        )
        == []
    )


# ---------------------------------------------------------------------------
# TI (irrigation) — consumptive water withdrawal
# ---------------------------------------------------------------------------


def _dadger_with_ti(rows: list[dict] | None):
    """Fake ``dadger`` exposing ``.ti(df=True)`` -> a TI frame (or ``None``)."""
    frame = None if rows is None else pd.DataFrame(rows)
    return SimpleNamespace(ti=lambda df=True: frame)


def test_ti_emits_per_stage_withdrawal(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    # calendar has 3 stages; taxa_1..3 map to stages 0..2 (plant 1 -> hydro_id 1).
    dadger = _dadger_with_ti(
        [{"codigo_usina": 1, "taxa_1": 5.0, "taxa_2": 7.0, "taxa_3": 9.0}]
    )
    table = convert_irrigation_withdrawal(_case(dadger, calendar), id_map)
    assert table is not None
    got = {
        (h, s): v
        for h, s, v in zip(
            table.column("hydro_id").to_pylist(),
            table.column("stage_id").to_pylist(),
            table.column("water_withdrawal_m3s").to_pylist(),
            strict=True,
        )
    }
    assert got == {(1, 0): 5.0, (1, 1): 7.0, (1, 2): 9.0}


def test_ti_zero_and_blank_skipped(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    # taxa 0.0 (no withdrawal) and NaN both contribute no row.
    dadger = _dadger_with_ti(
        [{"codigo_usina": 1, "taxa_1": 0.0, "taxa_2": None, "taxa_3": 4.0}]
    )
    table = convert_irrigation_withdrawal(_case(dadger, calendar), id_map)
    assert table is not None
    assert table.column("stage_id").to_pylist() == [2]
    assert table.column("water_withdrawal_m3s").to_pylist() == [4.0]


def _ti_rows(
    dadger: Dadger, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> dict[tuple[int, int], float]:
    table = convert_irrigation_withdrawal(_case(dadger, calendar), id_map)
    assert table is not None
    return dict(
        zip(
            zip(
                table.column("hydro_id").to_pylist(),
                table.column("stage_id").to_pylist(),
                strict=True,
            ),
            table.column("water_withdrawal_m3s").to_pylist(),
            strict=True,
        )
    )


def test_ti_a_blank_rate_in_a_deck_record_withdraws_nothing_at_its_stage(
    tmp_path: Path, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    dadger = _read_dadger(tmp_path, "TI    1   12.5       10.")
    assert _ti_rows(dadger, id_map, calendar) == {(1, 0): 12.5, (1, 2): 10.0}


def test_ti_a_stage_past_a_deck_record_withdraws_nothing(
    tmp_path: Path, id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    dadger = _read_dadger(tmp_path, "TI    1   12.5  11.")
    assert _ti_rows(dadger, id_map, calendar) == {(1, 0): 12.5, (1, 1): 11.0}


def test_ti_absent_returns_none(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    assert (
        convert_irrigation_withdrawal(_case(_dadger_with_ti(None), calendar), id_map)
        is None
    )


def test_ti_unoperated_plant_returns_none(
    id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    # plant 999 is not operated -> no rows -> None.
    dadger = _dadger_with_ti([{"codigo_usina": 999, "taxa_1": 5.0}])
    assert convert_irrigation_withdrawal(_case(dadger, calendar), id_map) is None


def test_ti_dormant_plant_returns_none(
    dormant_id_map: DecompIdMap, calendar: list[OperativeStage]
) -> None:
    dadger = _dadger_with_ti([{"codigo_usina": 1, "taxa_1": 5.0}])
    assert (
        convert_irrigation_withdrawal(_case(dadger, calendar), dormant_id_map) is None
    )


# EZ (percentual máximo do volume útil para acoplamento) is deliberately NOT
# converted as an operational max-storage cap: it is an FCF-coupling formulation
# detail, not an operational ceiling. Verified against dec_oper_usih on the
# mar-26 deck -- DECOMP holds SERRA MESA at VutilFim% = 64.14 % at the coupling,
# well above its EZ = 55 %, so the register does not bind the operation.
