"""Tests for the boundary-cut coupling resolution (``fcf/coupling.py``).

Tier 1, synthetic: a hand-built cascade and ``vazoes`` stand-in on the
``mar-26-rv2`` calendar shape (three weeks from 2026-03-14, then the rest of
April), coupled at April 2026.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from idecomp.decomp import Dadger, Vazoes

from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.units import C_M3S2HM3, MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.cadastro import (
    EffectiveCadastro,
    build_effective_cadastro,
)
from novomodelo_bridge.decomp.fcf.coupling import (
    BorrowedOwner,
    CouplingAuxiliary,
    coupling_auxiliary_lag_offsets,
    coupling_lag_offsets,
    lag_months,
    plan_coupling_auxiliaries,
    read_complexo_components,
    resolve_case_couplings,
    resolve_couplings,
    source_only_lag_inflows,
    unseeded_lag_months,
)
from novomodelo_bridge.decomp.fcf.mapper import HydroCoupling, map_boundary_cuts
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage, build_operative_calendar
from tests._fcf_fixtures import (
    make_boundary_cuts,
    make_cut_record,
    make_manifest,
    make_slot,
    mapped_rows,
)
from tests.conftest import write_filling_overlay

# novomodelo policy.fbs entity_type of a hydro's storage slot, restated as
# test_fcf_mapper restates it.
_HYDRO_STORAGE = 0


def _stage(index: int, start: date, end: date) -> OperativeStage:
    return OperativeStage(
        index=index,
        start_date=start,
        end_date=end,
        season_id=start.month - 1,
        block_hours=((end - start).days * 24.0,),
    )


_CALENDAR = (
    _stage(0, date(2026, 3, 14), date(2026, 3, 21)),
    _stage(1, date(2026, 3, 21), date(2026, 3, 28)),
    _stage(2, date(2026, 3, 28), date(2026, 4, 4)),
    _stage(3, date(2026, 4, 4), date(2026, 5, 1)),
)
_MONTHS = lag_months(2026, 4)

#: code: (tipo_regulacao, posto, codigo_usina_jusante, volume_minimo)
_PLANTS = {
    1: ("M", 1, 2, 100.0),
    2: ("D", 2, 0, 0.0),
    147: ("M", 147, 0, 40.0),
    146: ("D", 146, 0, 0.0),
    109: ("S", 109, 50, 30.0),
    50: ("D", 50, 1, 0.0),  # in hidr.dat only, crossed by 109's walk
    400: ("D", 400, 147, 0.0),  # walks onto a complex component
    305: ("D", 305, 0, 0.0),  # reaches the sink: no owner
    306: ("D", 306, 307, 0.0),
    307: ("D", 307, 306, 0.0),  # 306 <-> 307 is a cycle: no owner
    901: ("D", 901, 0, 0.0),  # a cut plant not converted
    501: ("D", 501, 502, 0.0),  # an NW plant draining to 502
    502: ("D", 502, 0, 0.0),
    503: ("M", 503, 0, 80.0),  # a reservoir
}


def _effective(
    *,
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]] | None = None,
    coupling_gauges: Mapping[int, tuple[int, ...]] | None = None,
    inflow_gauges: Mapping[int, tuple[int, ...]] | None = None,
) -> EffectiveCadastro:
    base = pd.DataFrame.from_dict(
        _PLANTS,
        orient="index",
        columns=["tipo_regulacao", "posto", "codigo_usina_jusante", "volume_minimo"],
    )
    base["nome_usina"] = [f"PLANT {code}" for code in base.index]
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=len(_CALENDAR),
        stage_varying={} if stage_varying is None else stage_varying,
        coupling_gauges={} if coupling_gauges is None else coupling_gauges,
        inflow_gauges={} if inflow_gauges is None else inflow_gauges,
    )


def _id_map(*codes: int, dormant: tuple[int, ...] = ()) -> DecompIdMap:
    return DecompIdMap(
        bus_codes=(1,),
        bus_names=("SE",),
        hydro_codes=codes,
        dormant_hydro_codes=dormant,
    )


def test_lag_months_starts_at_the_cut_month_and_crosses_the_year() -> None:
    months = lag_months(2026, 2)

    assert months[:3] == ((2026, 2), (2026, 1), (2025, 12))
    assert len(months) == 12
    assert months[-1] == (2025, 3)


def test_resolve_couplings_follows_own_row_complex_and_downstream_plant() -> None:
    # The last stage's floor (120 hm³) is the one the cut attaches at.
    effective = _effective(
        stage_varying={(1, "volume_minimo"): (100.0, 100.0, 100.0, 120.0)}
    )
    id_map = _id_map(1, 2, 109, 146, 147, 305, 306, 400)

    resolution = resolve_couplings(
        (1, 2, 132, 901), id_map, effective, {132: [147, 146]}, past_case_fillings=()
    )

    assert resolution.couplings == (
        HydroCoupling(1, 0, 120.0),
        HydroCoupling(2, 1, None),
        HydroCoupling(109, 0, None),
        HydroCoupling(146, 2, None),
        HydroCoupling(147, 2, 40.0),
        HydroCoupling(400, 2, None),
    )
    assert resolution.borrowed == (
        BorrowedOwner(109, 1, via_complex=False),
        BorrowedOwner(146, 132, via_complex=True),
        BorrowedOwner(147, 132, via_complex=True),
        BorrowedOwner(400, 132, via_complex=False),
    )
    assert resolution.unowned == (305, 306)


def test_resolve_couplings_ignores_a_complex_absent_from_the_cut() -> None:
    resolution = resolve_couplings(
        (1,),
        _id_map(147),
        _effective(),
        {132: [147], 1: [999]},
        past_case_fillings=(),
    )

    assert resolution.couplings == ()
    assert resolution.unowned == (147,)


def test_an_nw_plant_binds_to_its_own_cut_row(decomp_mini_case: DecompCase) -> None:
    id_map = decomp_mini_case.id_map
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    estrela = 260

    resolution = resolve_couplings(
        (estrela,), id_map, effective, {}, past_case_fillings=()
    )

    assert estrela in id_map.dormant_hydro_codes
    assert HydroCoupling(id_map.hydro_id(estrela), 0, None) in resolution.couplings
    assert estrela not in resolution.unowned
    assert all(owner.plant_code != estrela for owner in resolution.borrowed)


def test_a_reservoir_the_case_does_not_operate_takes_no_storage_term() -> None:
    resolution = resolve_couplings(
        (503,), _id_map(503, dormant=(503,)), _effective(), {}, past_case_fillings=()
    )

    assert resolution.couplings == (HydroCoupling(503, 0, None),)


def test_a_dormant_reservoir_takes_no_storage_term_at_any_last_stage_minimum() -> None:
    effective = _effective(
        stage_varying={(503, "volume_minimo"): (80.0, 80.0, 80.0, 120.0)}
    )

    held = resolve_couplings(
        (503,), _id_map(503, dormant=(503,)), effective, {}, past_case_fillings=()
    )
    operated = resolve_couplings(
        (503,), _id_map(503), effective, {}, past_case_fillings=()
    )

    assert held.couplings == (HydroCoupling(503, 0, None),)
    assert operated.couplings == (HydroCoupling(503, 0, 120.0),)


_FILLING_FLOORS = {(503, "volume_minimo"): (80.0, 80.0, 80.0, 120.0)}


def test_a_filling_past_the_case_takes_no_storage_term_and_is_listed_as_unpriced() -> (
    None
):
    resolution = resolve_couplings(
        (503,),
        _id_map(503),
        _effective(stage_varying=_FILLING_FLOORS),
        {},
        past_case_fillings=(503,),
    )

    assert resolution.couplings == (HydroCoupling(503, 0, None),)
    assert resolution.unpriced_fillings == (503,)


def test_a_filling_inside_the_case_keeps_its_storage_floor() -> None:
    resolution = resolve_couplings(
        (503,),
        _id_map(503),
        _effective(stage_varying=_FILLING_FLOORS),
        {},
        past_case_fillings=(),
    )

    assert resolution.couplings == (HydroCoupling(503, 0, 120.0),)
    assert resolution.unpriced_fillings == ()


@pytest.mark.parametrize(
    ("plant_codes", "id_map", "code"),
    [
        pytest.param((503,), _id_map(503, dormant=(503,)), 503, id="dormant"),
        pytest.param((2,), _id_map(2), 2, id="run-of-river"),
        pytest.param((1,), _id_map(109), 109, id="borrowed"),
    ],
)
def test_a_past_case_code_without_a_storage_term_is_not_listed(
    plant_codes: tuple[int, ...], id_map: DecompIdMap, code: int
) -> None:
    resolution = resolve_couplings(
        plant_codes, id_map, _effective(), {}, past_case_fillings=(code,)
    )

    (coupling,) = resolution.couplings
    assert coupling.storage_floor_hm3 is None
    assert resolution.unpriced_fillings == ()


def test_a_filling_past_the_case_maps_to_no_storage_term_and_keeps_its_inflow_lags() -> (
    None
):
    resolution = resolve_couplings(
        (503,),
        _id_map(503),
        _effective(stage_varying=_FILLING_FLOORS),
        {},
        past_case_fillings=(503,),
    )
    cuts = make_boundary_cuts(
        (503,),
        (make_cut_record(pi_varm=(2.0,), pi_qafl=((0.5,) + (0.0,) * 11,), rhs=7.0),),
    )
    manifest = make_manifest([make_slot(_HYDRO_STORAGE, 503, 0)])

    mapped = mapped_rows(
        map_boundary_cuts(cuts, manifest, resolution.couplings, inflow_lag_depth=1).cuts
    )[0]

    assert mapped.coefficients[0] == 0.0
    assert mapped.intercept == pytest.approx(7.0 * MEAN_MONTH_HOURS)
    assert mapped.inflow_lag_coefficients == {
        503: pytest.approx((0.5 * MEAN_MONTH_HOURS * C_M3S2HM3,))
    }


_CAMARGOS_UH = "UH    1  10        96.13               1     {field_7}          60."


@pytest.mark.parametrize(
    ("field_7", "unpriced"),
    [pytest.param(5, (1,), id="past-the-case"), pytest.param(3, (), id="inside")],
)
def test_resolve_case_couplings_reads_the_fillings_past_the_case_from_the_deck(
    tmp_path: Path, field_7: int, unpriced: tuple[int, ...]
) -> None:
    deck = write_filling_overlay(tmp_path / "deck")
    dadger = deck / "dadger.rv2"
    dadger.write_bytes(
        dadger.read_bytes()
        .decode("latin-1")
        .replace(_CAMARGOS_UH.format(field_7=3), _CAMARGOS_UH.format(field_7=field_7))
        .encode("latin-1")
    )
    case = DecompCase.from_directory(deck)
    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)

    resolution = resolve_case_couplings(case, effective, (1,))

    (camargos,) = (
        coupling
        for coupling in resolution.couplings
        if case.id_map.hydro_code(coupling.hydro_id) == 1
    )
    assert camargos.storage_floor_hm3 == (
        None if unpriced else effective.value(1, "volume_minimo", 3)
    )
    assert resolution.unpriced_fillings == unpriced


def _trunk(column: str, values: tuple[float, ...]) -> pd.DataFrame:
    return pd.DataFrame({"estagio": [1, 2, 3], column: list(values)})


def _terminal_fan(column: str, value: float) -> pd.DataFrame:
    """A monthly scenario table holding only the terminal stage, whose rows
    the deterministic trunk never reads."""
    return pd.DataFrame({"estagio": [4], "cenario": [1], column: [value]})


def test_coupling_lag_offsets_month_weights_the_deterministic_stages() -> None:
    """Hydro 1 couples on posto 11 but operates on posto 1; hydro 2's postos
    agree and its offset vanishes."""
    effective = _effective(coupling_gauges={1: (11, 11, 11, 11)})
    vazoes = SimpleNamespace(
        previsoes_com_postos_artificiais=pd.DataFrame(
            {"estagio": [1, 2, 3], "11": [10.0, 20.0, 30.0], "2": [5.0, 5.0, 5.0]}
        ),
        previsoes=pd.DataFrame(
            {"estagio": [1, 2, 3], "1": [4.0, 4.0, 4.0], "2": [5.0, 5.0, 5.0]}
        ),
        cenarios_calculados_com_postos_artificiais=_terminal_fan("11", 900.0),
        cenarios_gerados=_terminal_fan("1", 0.0),
    )
    couplings = (HydroCoupling(1, 0, 0.0), HydroCoupling(2, 1, None))

    offsets = coupling_lag_offsets(
        vazoes, effective, _id_map(1, 2), _CALENDAR, _MONTHS, couplings
    )

    assert set(offsets) == {1}
    april, march, *rest = offsets[1]
    assert april == pytest.approx(3 / 30 * 26.0)
    assert march == pytest.approx((7 * 6.0 + 7 * 16.0 + 4 * 26.0) / 31)
    assert rest == [0.0] * 10


#: January 2026 RV0: six weeks from 2025-12-27, then the rest of February.
_RV0_CALENDAR = tuple(
    build_operative_calendar(date(2025, 12, 27), [[168.0]] * 6 + [[528.0]])
)
_RV0_MONTHS = lag_months(2026, 2)


def _rv0_trunk(column: str, values: tuple[float, ...]) -> pd.DataFrame:
    return pd.DataFrame({"estagio": [1, 2, 3, 4, 5, 6], column: list(values)})


def test_coupling_lag_offsets_leave_out_the_days_before_the_operative_month() -> None:
    effective = _effective(coupling_gauges={1: (11,)})
    vazoes = SimpleNamespace(
        previsoes_com_postos_artificiais=_rv0_trunk(
            "11", (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        ),
        previsoes=_rv0_trunk("1", (4.0,) * 6),
        cenarios_calculados_com_postos_artificiais=pd.DataFrame(
            {"estagio": [7], "cenario": [1], "11": [900.0]}
        ),
        cenarios_gerados=pd.DataFrame({"estagio": [7], "cenario": [1], "1": [0.0]}),
    )

    offsets = coupling_lag_offsets(
        vazoes,
        effective,
        _id_map(1),
        _RV0_CALENDAR,
        _RV0_MONTHS,
        (HydroCoupling(1, 0, 0.0),),
    )

    february, january, *rest = offsets[1]
    assert february == pytest.approx(6 / 28 * 56.0)
    assert january == pytest.approx(
        (2 * 6.0 + 7 * (16.0 + 26.0 + 36.0 + 46.0) + 1 * 56.0) / 31
    )
    # The first week's 27/12..31/12 belong to no lag month.
    assert rest == [0.0] * 10


def test_coupling_lag_offsets_rejects_a_missing_posto() -> None:
    effective = _effective(coupling_gauges={1: (11, 11, 11, 11)})
    vazoes = SimpleNamespace(
        previsoes_com_postos_artificiais=_trunk("1", (1.0, 1.0, 1.0)),
        previsoes=_trunk("1", (1.0, 1.0, 1.0)),
        cenarios_calculados_com_postos_artificiais=_terminal_fan("1", 1.0),
        cenarios_gerados=_terminal_fan("1", 1.0),
    )

    with pytest.raises(ValueError, match="no posto 11 column"):
        coupling_lag_offsets(
            vazoes,
            effective,
            _id_map(1),
            _CALENDAR,
            _MONTHS,
            (HydroCoupling(1, 0, 0.0),),
        )


def test_source_only_lag_inflows_join_history_and_trunk_on_the_coupling_posto() -> None:
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame({"mes": [1, 2], "901": [100.0, 200.0]}),
        observacoes_semanais=pd.DataFrame({"semana": [1, 2], "901": [300.0, 400.0]}),
        previsoes_com_postos_artificiais=_trunk("901", (10.0, 20.0, 30.0)),
        cenarios_calculados_com_postos_artificiais=_terminal_fan("901", 900.0),
    )

    inflows = source_only_lag_inflows(
        vazoes, _effective(), (1, 901, 999), (1, 2), _CALENDAR, _MONTHS
    )

    assert set(inflows) == {1}  # plant 999 has no hidr.dat row, so no posto
    april, march, february, january, *rest = inflows[1]
    assert april == pytest.approx(3 / 30 * 30.0)
    assert march == pytest.approx(
        (6 * 300.0 + 7 * 400.0 + 7 * 10.0 + 7 * 20.0 + 4 * 30.0) / 31
    )
    # February is the observed month alone: the first week's 28/02 is dropped.
    assert february == pytest.approx(200.0)
    assert january == pytest.approx(100.0)
    assert rest == [0.0] * 8


def test_source_only_lag_inflows_keep_the_observed_month_the_study_starts_in() -> None:
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame(
            {"mes": [1, 2, 3], "901": [100.0, 200.0, 300.0]}
        ),
        observacoes_semanais=None,
        previsoes_com_postos_artificiais=_rv0_trunk(
            "901", (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        ),
        cenarios_calculados_com_postos_artificiais=pd.DataFrame(
            {"estagio": [7], "cenario": [1], "901": [900.0]}
        ),
    )

    inflows = source_only_lag_inflows(
        vazoes, _effective(), (901,), (0,), _RV0_CALENDAR, _RV0_MONTHS
    )

    february, january, december, november, october, *rest = inflows[0]
    assert february == pytest.approx(6 / 28 * 60.0)
    assert january == pytest.approx(
        (2 * 10.0 + 7 * (20.0 + 30.0 + 40.0 + 50.0) + 1 * 60.0) / 31
    )
    # December 2025 is observed up to the study start and keeps its value.
    assert (december, november, october) == (300.0, 200.0, 100.0)
    assert rest == [0.0] * 7


def test_unseeded_lag_months_is_empty_when_the_observations_cover_every_month() -> None:
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame(
            {"mes": list(range(1, 11)), "901": [100.0] * 10}
        ),
        observacoes_semanais=pd.DataFrame({"semana": [1, 2], "901": [300.0, 400.0]}),
    )

    assert unseeded_lag_months(vazoes, _CALENDAR, _MONTHS) == ()


def test_unseeded_lag_months_list_the_months_before_the_observed_ones() -> None:
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame({"mes": [1, 2], "901": [100.0, 200.0]}),
        observacoes_semanais=None,
    )

    # March and April are the study's own months, which the study fills.
    assert unseeded_lag_months(vazoes, _CALENDAR, _MONTHS) == (
        (2025, 12),
        (2025, 11),
        (2025, 10),
        (2025, 9),
        (2025, 8),
        (2025, 7),
        (2025, 6),
        (2025, 5),
    )


def test_unseeded_lag_months_leave_out_a_month_observed_part_of_the_way() -> None:
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame(
            {"mes": [1, 2, 3], "901": [100.0, 200.0, 300.0]}
        ),
        observacoes_semanais=None,
    )

    # December 2025 is observed only up to the study start on 27/12.
    assert unseeded_lag_months(vazoes, _RV0_CALENDAR, _RV0_MONTHS) == (
        (2025, 9),
        (2025, 8),
        (2025, 7),
        (2025, 6),
        (2025, 5),
        (2025, 4),
        (2025, 3),
    )


def test_unseeded_lag_months_are_every_earlier_month_without_observation_tables() -> (
    None
):
    vazoes = SimpleNamespace(observacoes_mensais=None, observacoes_semanais=None)

    assert unseeded_lag_months(vazoes, _CALENDAR, _MONTHS) == _MONTHS[2:]


def test_unseeded_lag_months_are_the_months_read_as_zero_for_every_posto() -> None:
    """The deck's observation tables hold a column per posto, so a month is
    covered for every posto or for none."""
    vazoes = SimpleNamespace(
        observacoes_mensais=pd.DataFrame(
            {"mes": [1, 2], "1": [110.0, 210.0], "901": [100.0, 200.0]}
        ),
        observacoes_semanais=pd.DataFrame(
            {"semana": [1, 2], "1": [310.0, 410.0], "901": [300.0, 400.0]}
        ),
        previsoes_com_postos_artificiais=pd.DataFrame(
            {"estagio": [1, 2, 3], "1": [11.0, 21.0, 31.0], "901": [10.0, 20.0, 30.0]}
        ),
        cenarios_calculados_com_postos_artificiais=pd.DataFrame(
            {"estagio": [4], "cenario": [1], "1": [910.0], "901": [900.0]}
        ),
    )

    inflows = source_only_lag_inflows(
        vazoes, _effective(), (1, 901), (0, 1), _CALENDAR, _MONTHS
    )
    unseeded = unseeded_lag_months(vazoes, _CALENDAR, _MONTHS)

    assert unseeded
    for index in (0, 1):
        read_as_zero = {
            month
            for month, value in zip(_MONTHS, inflows[index], strict=True)
            if month < (2026, 3) and value == 0.0
        }
        assert read_as_zero == set(unseeded)


def _monthly_gap_vazoes() -> SimpleNamespace:
    """Plant 1 reads its cut row on posto 11 and plant 2 on its own posto;
    posto 901 is a cut plant's that the case does not convert."""
    empty = pd.DataFrame({"estagio": [], "11": [], "1": []})
    return SimpleNamespace(
        previsoes_com_postos_artificiais=empty,
        previsoes=empty,
        cenarios_calculados_com_postos_artificiais=pd.DataFrame(
            {
                "estagio": [1, 2, 2],
                "cenario": [1, 1, 2],
                "11": [30.0, 65.0, 50.0],
                "2": [5.0, 8.0, 7.0],
                "901": [0.0, 3.0, -7.0],
            }
        ),
        cenarios_gerados=pd.DataFrame(
            {
                "estagio": [1, 2, 2],
                "cenario": [1, 1, 2],
                "1": [10.0, 60.0, 70.0],
                "2": [5.0, 8.0, 7.0],
            }
        ),
    )


def test_plan_coupling_auxiliaries_covers_differing_and_source_only_plants() -> None:
    """Plant 2's coupling inflow is its own and cut plant 999 is not in
    ``hidr.dat``, so neither takes an auxiliary."""
    auxiliaries = plan_coupling_auxiliaries(
        _monthly_gap_vazoes(),
        _effective(coupling_gauges={1: (11, 11)}),
        _id_map(1, 2),
        _MONTHLY_CALENDAR,
        (1, 2, 901, 999),
        {},
    )

    assert auxiliaries == (
        CouplingAuxiliary(
            plant_code=1,
            hydro_id=1001,
            name="ACOPL-1 PLANT 1",
            plant_index=0,
            coupling_posto=11,
            operation_posto=1,
            shift_m3s=20.0,
            terminal_inflows_m3s=(25.0, 0.0),
            max_gap_m3s=20.0,
        ),
        CouplingAuxiliary(
            plant_code=901,
            hydro_id=1901,
            name="ACOPL-901 PLANT 901",
            plant_index=2,
            coupling_posto=901,
            operation_posto=None,
            shift_m3s=7.0,
            terminal_inflows_m3s=(10.0, 0.0),
            max_gap_m3s=7.0,
        ),
    )
    assert [auxiliary.coupling for auxiliary in auxiliaries] == [
        HydroCoupling(1001, 0),
        HydroCoupling(1901, 2),
    ]


def test_plan_coupling_auxiliaries_needs_the_terminal_coupling_fan() -> None:
    vazoes = _monthly_gap_vazoes()
    vazoes.cenarios_calculados_com_postos_artificiais = None

    with pytest.raises(FieldParseError, match="no terminal coupling fan") as raised:
        plan_coupling_auxiliaries(
            vazoes, _effective(), _id_map(1), _MONTHLY_CALENDAR, (1,), {}
        )

    assert raised.value.path == "vazoes.rvN"
    assert raised.value.field == "cenarios_calculados_com_postos_artificiais"


def test_plan_coupling_auxiliaries_needs_a_coupling_row_per_terminal_scenario() -> None:
    vazoes = _monthly_gap_vazoes()
    extra = pd.DataFrame(
        {"estagio": [2], "cenario": [3], "11": [40.0], "2": [6.0], "901": [0.0]}
    )
    vazoes.cenarios_calculados_com_postos_artificiais = pd.concat(
        [vazoes.cenarios_calculados_com_postos_artificiais, extra], ignore_index=True
    )

    with pytest.raises(
        FieldParseError, match="3 terminal coupling scenarios for 2"
    ) as raised:
        plan_coupling_auxiliaries(
            vazoes, _effective(), _id_map(1), _MONTHLY_CALENDAR, (1,), {}
        )

    assert raised.value.path == "vazoes.rvN"
    assert raised.value.field == "cenarios_calculados_com_postos_artificiais"


def test_coupling_auxiliary_lag_offsets_give_the_shift_back_over_the_last_stage() -> (
    None
):
    shifted = CouplingAuxiliary(
        plant_code=1,
        hydro_id=1001,
        name="ACOPL-1",
        plant_index=0,
        coupling_posto=11,
        operation_posto=1,
        shift_m3s=20.0,
        terminal_inflows_m3s=(25.0, 0.0),
        max_gap_m3s=20.0,
    )
    unshifted = CouplingAuxiliary(
        plant_code=2,
        hydro_id=1002,
        name="ACOPL-2",
        plant_index=1,
        coupling_posto=2,
        operation_posto=2,
        shift_m3s=0.0,
        terminal_inflows_m3s=(3.0, 1.0),
        max_gap_m3s=3.0,
    )

    offsets = coupling_auxiliary_lag_offsets((shifted, unshifted), _CALENDAR, _MONTHS)

    assert list(offsets) == [1001]
    april, march, *rest = offsets[1001]
    # The last stage covers 4-30 April, 27 of its 30 days.
    assert april == pytest.approx(-20.0 * 27 / 30)
    assert march == 0.0
    assert rest == [0.0] * 10


def _split_group_vazoes(*, terminal_gaps: tuple[float, float]) -> SimpleNamespace:
    """NW plant 501 (posto 501) above plant 502 (posto 502).

    The operation tables give 502 the whole group's flow: its coupling inflow
    plus 501's, and *terminal_gaps* on the two terminal scenarios. 501's own
    operation value is 0.
    """
    c501, c502 = (10.0, 20.0, 30.0), (5.0, 5.0, 5.0)
    fan501, fan502 = (100.0, 150.0), (40.0, 55.0)
    fan = pd.DataFrame({"estagio": [4, 4], "cenario": [1, 2]})
    return SimpleNamespace(
        previsoes_com_postos_artificiais=pd.DataFrame(
            {"estagio": [1, 2, 3], "501": c501, "502": c502}
        ),
        previsoes=pd.DataFrame(
            {
                "estagio": [1, 2, 3],
                "501": [0.0] * 3,
                "502": [a + b for a, b in zip(c501, c502, strict=True)],
            }
        ),
        cenarios_calculados_com_postos_artificiais=fan.assign(
            **{"501": fan501, "502": fan502}
        ),
        cenarios_gerados=fan.assign(
            **{
                "501": [0.0, 0.0],
                "502": [
                    a + b + gap
                    for a, b, gap in zip(fan501, fan502, terminal_gaps, strict=True)
                ],
            }
        ),
    )


_SPLIT_COUPLINGS = (HydroCoupling(501, 0, None), HydroCoupling(502, 1, None))


def test_a_split_group_carries_no_lag_offset() -> None:
    offsets = coupling_lag_offsets(
        _split_group_vazoes(terminal_gaps=(1.0, 0.0)),
        _effective(),
        _id_map(501, 502, dormant=(501,)),
        _CALENDAR,
        _MONTHS,
        _SPLIT_COUPLINGS,
    )

    assert offsets == {}


def test_a_fallback_group_keeps_its_lag_offset() -> None:
    offsets = coupling_lag_offsets(
        _split_group_vazoes(terminal_gaps=(0.0, 1.5)),
        _effective(),
        _id_map(501, 502, dormant=(501,)),
        _CALENDAR,
        _MONTHS,
        _SPLIT_COUPLINGS,
    )

    assert set(offsets) == {501, 502}
    assert offsets[501][0] == pytest.approx(3 / 30 * 30.0)


def test_a_split_group_auxiliary_carries_only_the_terminal_gap() -> None:
    """The case gives 501 its own coupling inflow, so 502's auxiliary carries
    the 1 m³/s the operation tables add beyond the two coupling inflows."""
    auxiliaries = plan_coupling_auxiliaries(
        _split_group_vazoes(terminal_gaps=(1.0, 0.0)),
        _effective(),
        _id_map(501, 502, dormant=(501,)),
        _CALENDAR,
        (501, 502),
        {},
    )

    assert [
        (a.plant_code, a.shift_m3s, a.terminal_inflows_m3s) for a in auxiliaries
    ] == [(502, 1.0, (0.0, 1.0))]


def test_a_fallback_group_auxiliaries_carry_both_coupling_inflows() -> None:
    """The gap breaks the split, so the case carries the whole group on 502
    and 501's auxiliary takes all of 501's coupling inflow."""
    auxiliaries = plan_coupling_auxiliaries(
        _split_group_vazoes(terminal_gaps=(0.0, 1.5)),
        _effective(),
        _id_map(501, 502, dormant=(501,)),
        _CALENDAR,
        (501, 502),
        {},
    )

    assert [
        (a.plant_code, a.shift_m3s, a.terminal_inflows_m3s) for a in auxiliaries
    ] == [(501, 0.0, (100.0, 150.0)), (502, 151.5, (51.5, 0.0))]


#: Plant 1's dated ``AC NUMPOS``: posto 50 until the last stage, posto 60 from it.
#: With no ``AC NPOSNW`` it operates on posto 50 at stage 0 and couples on posto 60.
_DATED_NUMPOS = {1: (50, 50, 50, 60)}


def _dated_numpos_vazoes() -> SimpleNamespace:
    """Each table also carries the other posto's column with a value nothing
    should read, so a read on the wrong posto changes the result."""
    fan = pd.DataFrame({"estagio": [4, 4], "cenario": [1, 2]})
    return SimpleNamespace(
        previsoes_com_postos_artificiais=pd.DataFrame(
            {"estagio": [1, 2, 3], "60": [10.0, 20.0, 30.0], "50": [999.0] * 3}
        ),
        previsoes=pd.DataFrame(
            {"estagio": [1, 2, 3], "50": [4.0] * 3, "60": [888.0] * 3}
        ),
        cenarios_calculados_com_postos_artificiais=fan.assign(
            **{"60": [100.0, 150.0], "50": [999.0, 999.0]}
        ),
        cenarios_gerados=fan.assign(**{"50": [90.0, 170.0], "60": [888.0, 888.0]}),
    )


def test_a_dated_numpos_offsets_the_coupling_inflow_from_the_stage_0_operation_inflow() -> (
    None
):
    offsets = coupling_lag_offsets(
        _dated_numpos_vazoes(),
        _effective(inflow_gauges=_DATED_NUMPOS),
        _id_map(1),
        _CALENDAR,
        _MONTHS,
        (HydroCoupling(1, 0, 0.0),),
    )

    # Coupling posto 60 (10, 20, 30) less operation posto 50 (4, 4, 4) leaves 6,
    # 16 and 26 on the three weeks; the last week holds 4 March days and 3 of
    # April's 30, and the first two weeks 7 March days each.
    april, march, *rest = offsets[1]
    assert april == pytest.approx(3 / 30 * 26.0)
    assert march == pytest.approx((7 * 6.0 + 7 * 16.0 + 4 * 26.0) / 31)
    assert rest == [0.0] * 10


def test_a_dated_numpos_plans_an_auxiliary_for_the_gap_between_its_two_postos() -> None:
    auxiliaries = plan_coupling_auxiliaries(
        _dated_numpos_vazoes(),
        _effective(inflow_gauges=_DATED_NUMPOS),
        _id_map(1),
        _CALENDAR,
        (1,),
        {},
    )

    # The terminal scenarios read 100 and 150 on posto 60 while the case carries
    # 90 and 170 from posto 50: gaps of 10 and -20, so the shift is 20 and the
    # auxiliary carries 30 and 0.
    assert auxiliaries == (
        CouplingAuxiliary(
            plant_code=1,
            hydro_id=1001,
            name="ACOPL-1 PLANT 1",
            plant_index=0,
            coupling_posto=60,
            operation_posto=50,
            shift_m3s=20.0,
            terminal_inflows_m3s=(30.0, 0.0),
            max_gap_m3s=20.0,
        ),
    )


def test_decomp_mini_gives_salto_an_auxiliary_for_its_terminal_gap_only(
    decomp_mini_case: DecompCase,
) -> None:
    id_map = decomp_mini_case.id_map
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    vazoes = Vazoes.read(str(decomp_mini_case.files.vazoes))
    calendar = decomp_mini_case.calendar
    resolution = resolve_couplings(
        id_map.hydro_codes, id_map, effective, {}, past_case_fillings=()
    )
    months = lag_months(calendar[-1].start_date.year, calendar[-1].start_date.month)
    estrela, salto = id_map.hydro_id(260), id_map.hydro_id(262)

    offsets = coupling_lag_offsets(
        vazoes, effective, id_map, calendar, months, resolution.couplings
    )
    auxiliaries = plan_coupling_auxiliaries(
        vazoes, effective, id_map, calendar, id_map.hydro_codes, {}
    )

    by_code = {auxiliary.plant_code: auxiliary for auxiliary in auxiliaries}
    assert estrela not in offsets
    assert salto not in offsets
    assert 260 not in by_code
    # Salto's coupling and operation fans read one posto and differ by 1 m³/s.
    assert by_code[262].coupling_posto == by_code[262].operation_posto == 294
    assert by_code[262].max_gap_m3s == pytest.approx(1.0)


#: Monthly stages only: January is the deterministic trunk, February the fan.
_MONTHLY_CALENDAR = (
    _stage(0, date(2026, 1, 1), date(2026, 2, 1)),
    _stage(1, date(2026, 2, 1), date(2026, 3, 1)),
)


def _monthly_vazoes() -> SimpleNamespace:
    """No weekly forecasts; January's single scenario and February's two."""
    empty = pd.DataFrame({"estagio": [], "11": [], "1": []})
    return SimpleNamespace(
        previsoes_com_postos_artificiais=empty,
        previsoes=empty,
        cenarios_calculados_com_postos_artificiais=pd.DataFrame(
            {"estagio": [1, 2, 2], "cenario": [1, 1, 2], "11": [30.0, 60.0, 70.0]}
        ),
        cenarios_gerados=pd.DataFrame(
            {"estagio": [1, 2, 2], "cenario": [1, 1, 2], "1": [10.0, 60.0, 70.0]}
        ),
    )


def test_coupling_lag_offsets_read_a_monthly_trunk_stage() -> None:
    effective = _effective(coupling_gauges={1: (11, 11)})

    offsets = coupling_lag_offsets(
        _monthly_vazoes(),
        effective,
        _id_map(1),
        _MONTHLY_CALENDAR,
        lag_months(2026, 2),
        (HydroCoupling(1, 0, 0.0),),
    )

    february, january, *rest = offsets[1]
    assert february == 0.0
    assert january == pytest.approx(20.0)
    assert rest == [0.0] * 10


def test_plan_coupling_auxiliaries_read_only_the_last_stage() -> None:
    """January's coupling inflow differs from the case's, February's does not."""
    auxiliaries = plan_coupling_auxiliaries(
        _monthly_vazoes(),
        _effective(coupling_gauges={1: (11, 11)}),
        _id_map(1),
        _MONTHLY_CALENDAR,
        (1,),
        {},
    )

    assert auxiliaries == ()


def test_read_complexo_components_groups_components_by_complex(tmp_path: Path) -> None:
    dadger = tmp_path / "dadger.rv2"
    dadger.write_text(
        "& CX  complexo componente\n"
        "CX  132  147\n"
        "CX  132  146\n"
        "CX  176  175\n"
        "UH  147  10\n",
        encoding="latin-1",
    )

    assert read_complexo_components(Dadger.read(str(dadger))) == {
        132: [147, 146],
        176: [175],
    }


def test_read_complexo_components_is_empty_without_cx_lines(tmp_path: Path) -> None:
    dadger = tmp_path / "dadger.rv2"
    dadger.write_text("UH  147  10\n", encoding="latin-1")

    assert read_complexo_components(Dadger.read(str(dadger))) == {}
