"""Tier-1 tests for the RHE stored-energy share helpers.

A synthetic ``EZ`` frame double, hand-built shares, and synthetic cadastros
for the energy chain and the share builder; the emitter that writes the
shares is exercised in ``test_rhe.py``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from novomodelo_bridge.core.stored_energy import cascade_share
from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
from novomodelo_bridge.decomp.converters.rhe_shares import (
    RheShare,
    build_rhe_shares,
    energy_chain_next,
    ez_cap_unmodeled_stages,
    is_stored_energy_reservoir,
    read_ez_fractions,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from tests.decomp.test_rhe import _hidr_frame, _hydro_row


class _EzDadger:
    def __init__(self, frame: pd.DataFrame | None) -> None:
        self._frame = frame

    def ez(self, df: bool = False) -> pd.DataFrame | None:
        return self._frame


def _ez_frame(rows: list[tuple[int, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["codigo_usina", "volume"])


def test_read_ez_fractions_converts_percent_to_fraction() -> None:
    dadger = _EzDadger(_ez_frame([(251, 55.0), (257, 100.0)]))

    assert read_ez_fractions(dadger) == {251: pytest.approx(0.55), 257: 1.0}


def test_read_ez_fractions_without_records_is_empty() -> None:
    assert read_ez_fractions(_EzDadger(None)) == {}
    assert read_ez_fractions(_EzDadger(_ez_frame([]))) == {}


def test_read_ez_fractions_rejects_a_percentage_above_100() -> None:
    with pytest.raises(ValueError, match="plant 251 gives 120.0%"):
        read_ez_fractions(_EzDadger(_ez_frame([(251, 120.0)])))


def _share(hydro_id: int, rho: float, useful: float, ez: float = 1.0) -> RheShare:
    return RheShare(cascade_share(hydro_id), (rho,), useful, ez)


def test_ez_cap_unmodeled_stages_without_a_capped_share_is_empty() -> None:
    shares = [(1.0, _share(0, 1.0, 100.0))]

    assert ez_cap_unmodeled_stages(shares, {0: 1e9}) == []


def test_ez_cap_unmodeled_stages_names_stages_whose_floor_exceeds_the_cap() -> None:
    shares = [(1.0, _share(0, 2.0, 100.0, ez=0.5)), (1.0, _share(1, 1.0, 1000.0))]

    # The capped share stores at most 2.0 * 100 * 0.5 = 100 MWh.
    assert ez_cap_unmodeled_stages(shares, {0: 100.0}) == []
    assert ez_cap_unmodeled_stages(shares, {0: 100.5}) == [0]


def test_ez_cap_unmodeled_stages_never_certifies_a_negative_share() -> None:
    shares = [(1.0, _share(0, 2.0, 100.0, ez=0.5)), (-1.0, _share(1, 1.0, 10.0))]

    assert ez_cap_unmodeled_stages(shares, {0: 0.0}) == [0]


def _chain_cadastro(
    energy_links: dict[int, tuple[int | None, ...]],
) -> EffectiveCadastro:
    """UP (1) -> GAP (3, not operated) -> DOWN (5); AGG (9, not operated)."""
    return EffectiveCadastro(
        base=_hidr_frame(
            {
                1: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=3),
                3: _hydro_row(tipo_regulacao="D", codigo_usina_jusante=5),
                5: _hydro_row(tipo_regulacao="M", codigo_usina_jusante=0),
                9: _hydro_row(tipo_regulacao="D", codigo_usina_jusante=5),
            }
        ),
        n_stages=1,
        stage_varying={},
        energy_links=energy_links,
    )


def test_energy_chain_next_without_a_link_is_the_next_operated_plant() -> None:
    effective = _chain_cadastro({})

    assert energy_chain_next(effective, 1, {1, 5}) == 5
    assert energy_chain_next(effective, 5, {1, 5}) is None


def test_energy_chain_next_follows_a_link_to_a_plant_outside_the_configuration() -> (
    None
):
    assert energy_chain_next(_chain_cadastro({1: (9,)}), 1, {1, 5}) == 9


def test_energy_chain_next_link_to_the_sink_ends_the_chain() -> None:
    assert energy_chain_next(_chain_cadastro({1: (0,)}), 1, {1, 5}) is None


def test_energy_chain_next_rejects_a_link_outside_hidr() -> None:
    with pytest.raises(ValueError, match="plant 1's AC JUSENA names plant 77"):
        energy_chain_next(_chain_cadastro({1: (77,)}), 1, {1, 5})


def test_stage_level_run_of_river_plant_has_no_share_of_its_ree() -> None:
    """A ``D`` plant with a dated ``AC COTVOL`` declares its whole cadastro
    range in ``hydros.json``, yet stores no energy in the REE it shares with a
    reservoir."""
    effective = EffectiveCadastro(
        base=_hidr_frame(
            {
                5: _hydro_row(tipo_regulacao="M"),
                7: _hydro_row(
                    tipo_regulacao="D", volume_minimo=100.0, volume_maximo=900.0
                ),
            }
        ),
        n_stages=1,
        stage_varying={},
        stage_level_codes=frozenset({7}),
    )
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 7))

    shares = build_rhe_shares(effective, id_map, {5: 1, 7: 1}, {})

    assert not is_stored_energy_reservoir(effective, 7)
    assert [s.share.hydro_id for s in shares.by_ree[1]] == [id_map.hydro_id(5)]
    assert shares.couplings == []


def _held_cadastro(
    volume_minimo: tuple[float, ...],
    volume_maximo: tuple[float, ...],
    others: dict[int, dict[str, object]] | None = None,
    downstream: int = 0,
) -> EffectiveCadastro:
    """Plant 7, a reservoir over 400-600 hm³ selected for its ``AC`` levels,
    with its ``AC VOLMIN``/``VOLMAX`` per stage."""
    held = {
        **_hydro_row(
            tipo_regulacao="M",
            volume_minimo=400.0,
            volume_maximo=600.0,
            codigo_usina_jusante=downstream,
        ),
        **{f"a{i}_cota_area": 0.0 for i in range(5)},
    }
    return EffectiveCadastro(
        base=_hidr_frame({7: held, **(others or {})}),
        n_stages=len(volume_minimo),
        stage_varying={
            (7, "volume_minimo"): volume_minimo,
            (7, "volume_maximo"): volume_maximo,
        },
        stage_level_codes=frozenset({7}),
    )


def test_a_reservoir_held_at_one_level_adds_no_useful_storage_to_its_ree() -> None:
    effective = _held_cadastro(
        (650.0, 650.0), (650.0, 650.0), others={5: _hydro_row(tipo_regulacao="M")}
    )
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 7))

    shares = build_rhe_shares(effective, id_map, {5: 1, 7: 1}, {})

    useful = {s.share.hydro_id: s.useful_hm3 for s in shares.by_ree[1]}
    assert useful == {id_map.hydro_id(5): 1000.0, id_map.hydro_id(7): 0.0}


def test_a_reservoir_held_at_one_level_keeps_its_cascade_share() -> None:
    effective = _held_cadastro((650.0, 650.0), (650.0, 650.0))
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(7,))
    hydro_id = id_map.hydro_id(7)

    [share] = build_rhe_shares(effective, id_map, {7: 1}, {}).by_ree[1]

    assert share.share == cascade_share(hydro_id)
    assert f"storage_free_h{hydro_id}" not in share.constants


def test_a_reservoir_level_that_changes_stores_no_energy_in_its_locked_stages() -> None:
    effective = _held_cadastro((450.0, 520.0), (450.0, 520.0))
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(7,))
    hydro_id = id_map.hydro_id(7)

    [share] = build_rhe_shares(effective, id_map, {7: 1}, {}).by_ree[1]

    assert share.max_energy_mwh(0) == 0.0
    assert share.max_energy_mwh(1) == 0.0
    assert share.share.coefficient == f"rho_free_mwh_h{hydro_id}"
    assert share.share.parameters[f"rho_free_mwh_h{hydro_id}"].endswith(
        f"* @storage_free_h{hydro_id}"
    )
    assert share.constants[f"storage_free_h{hydro_id}"] == (0.0, 0.0)


def test_a_reservoir_level_held_in_some_stages_stores_energy_only_where_free() -> None:
    effective = _held_cadastro((450.0, 400.0), (450.0, 600.0))
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(7,))
    hydro_id = id_map.hydro_id(7)

    [share] = build_rhe_shares(effective, id_map, {7: 1}, {}).by_ree[1]

    assert share.max_energy_mwh(0) == 0.0
    assert share.max_energy_mwh(1) > 0.0
    assert share.constants[f"storage_free_h{hydro_id}"] == (0.0, 1.0)


def test_a_reservoir_level_that_changes_gives_the_ree_below_no_energy_in_its_locked_stages() -> (
    None
):
    effective = _held_cadastro(
        (450.0, 520.0),
        (450.0, 520.0),
        others={5: _hydro_row(tipo_regulacao="D")},
        downstream=5,
    )
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(5, 7))
    hydro_id = id_map.hydro_id(7)

    shares = build_rhe_shares(effective, id_map, {5: 2, 7: 1}, {7: 0.5})

    [below] = shares.by_ree[2]
    assert below.share.coefficient == f"rho_free_ez_mwh_h{hydro_id}"
    assert [below.max_energy_mwh(stage) for stage in range(2)] == [0.0, 0.0]


def test_a_reservoir_share_counts_its_range_widened_out_to_its_stage_volumes() -> None:
    """The ``COTVOL`` of 307 m lies at 350 hm³ on ``300 + 0.02·V``, below the
    400-600 hm³ operating range."""
    row = {
        **_hydro_row(
            tipo_regulacao="M", a0=300.0, volume_minimo=400.0, volume_maximo=600.0
        ),
        "a1_volume_cota": 0.02,
        **{f"a{i}_cota_area": 0.0 for i in range(5)},
    }
    effective = EffectiveCadastro(
        base=_hidr_frame({7: row}),
        n_stages=1,
        stage_varying={},
        cota_polynomials={7: ((307.0, 0.0, 0.0, 0.0, 0.0),)},
        stage_level_codes=frozenset({7}),
    )
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(7,))

    shares = build_rhe_shares(effective, id_map, {7: 1}, {})

    assert [s.useful_hm3 for s in shares.by_ree[1]] == [pytest.approx(250.0)]
    assert shares.by_ree[1][0].share == cascade_share(id_map.hydro_id(7))
