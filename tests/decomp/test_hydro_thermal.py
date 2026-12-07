"""Tests for the DECOMP hydro and thermal converters."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pandas as pd
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
from novomodelo_bridge.decomp.converters.hydro import (
    TurbineLimits,
    _build_split_unit_groups,
    _evaporation_coefficients_mm,
    _evaporation_flag_codes,
    convert_energy_productivity,
    convert_hydros,
    convert_initial_storage,
    convert_production_models,
    outage_stage_model,
    read_hidr,
    unit_group_buses,
)
from novomodelo_bridge.decomp.converters.thermal import (
    convert_thermal_bounds,
    convert_thermals,
    ct_submarkets,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import build_operative_calendar
from tests.conftest import make_decomp_case
from tests.decomp.conftest import flat_turbine_limits

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from idecomp.decomp import Dadger

_EVAPORATION_COLUMNS = (
    "evaporacao_JAN",
    "evaporacao_FEV",
    "evaporacao_MAR",
    "evaporacao_ABR",
    "evaporacao_MAI",
    "evaporacao_JUN",
    "evaporacao_JUL",
    "evaporacao_AGO",
    "evaporacao_SET",
    "evaporacao_OUT",
    "evaporacao_NOV",
    "evaporacao_DEZ",
)


def _evaporation_hidr(rows: Mapping[int, Sequence[float]]) -> pd.DataFrame:
    """A ``hidr``-shaped frame carrying only the 12 monthly evaporation columns."""
    df = pd.DataFrame(
        {
            code: dict(zip(_EVAPORATION_COLUMNS, vals, strict=True))
            for code, vals in rows.items()
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _evaporation_effective(
    hidr: pd.DataFrame,
    n_stages: int = 3,
    overrides: dict[tuple[int, int], tuple[float, ...]] | None = None,
) -> EffectiveCadastro:
    return EffectiveCadastro(
        base=hidr,
        n_stages=n_stages,
        stage_varying={},
        evaporation_coefficients=overrides or {},
    )


class TestEvaporationEmission:
    """Reservoir-evaporation conversion: the per-plant
    UH ``evaporacao`` flag switches it on; the 12 monthly mm rates come from
    ``hidr.dat`` in calendar order (Jan..Dec), with ``AC COFEVA`` applied."""

    def test_coefficients_are_hidr_months_jan_to_dec(self) -> None:
        months = [0, 2, 29, 40, 51, 46, 32, 23, 24, 15, 4, 7]
        hidr = _evaporation_hidr({7: months})
        coefficients, varies = _evaporation_coefficients_mm(
            _evaporation_effective(hidr), 7, (7, 7, 8)
        )
        assert coefficients == [float(m) for m in months]
        assert varies == []

    def test_cofeva_replaces_its_month(self) -> None:
        hidr = _evaporation_hidr({7: [5.0] * 12})
        effective = _evaporation_effective(hidr, overrides={(7, 10): (0.0, 0.0, 0.0)})
        coefficients, varies = _evaporation_coefficients_mm(effective, 7, (7, 7, 8))
        assert coefficients == [5.0] * 9 + [0.0] + [5.0] * 2
        assert varies == []

    def test_month_takes_the_value_of_its_first_stage(self) -> None:
        # Stages 0-1 read July, stage 2 August; a COFEVA dated at stage 1
        # changes July inside the month and August before it is read.
        hidr = _evaporation_hidr({7: [5.0] * 12})
        effective = _evaporation_effective(
            hidr,
            overrides={(7, 7): (5.0, 9.0, 9.0), (7, 8): (5.0, 3.0, 3.0)},
        )
        coefficients, varies = _evaporation_coefficients_mm(effective, 7, (7, 7, 8))
        assert coefficients is not None
        assert coefficients[6] == 5.0
        assert coefficients[7] == 3.0
        assert varies == [[7, "", "JUL", 5.0, "1"]]

    def test_unread_month_takes_the_last_stage_value(self) -> None:
        hidr = _evaporation_hidr({7: [5.0] * 12})
        effective = _evaporation_effective(hidr, overrides={(7, 1): (5.0, 5.0, 8.0)})
        coefficients, _ = _evaporation_coefficients_mm(effective, 7, (7, 7, 8))
        assert coefficients is not None
        assert coefficients[0] == 8.0

    def test_all_zero_months_is_none(self) -> None:
        hidr = _evaporation_hidr({7: [0.0] * 12})
        assert _evaporation_coefficients_mm(_evaporation_effective(hidr), 7, (7,)) == (
            None,
            [],
        )

    def test_absent_plant_is_none(self) -> None:
        hidr = _evaporation_hidr({7: [1.0] * 12})
        assert _evaporation_coefficients_mm(_evaporation_effective(hidr), 99, (7,)) == (
            None,
            [],
        )

    def test_missing_columns_is_none_not_keyerror(self) -> None:
        # A hidr frame without the evaporation columns (e.g. a partial fixture)
        # yields None rather than raising, so a stray UH flag never crashes.
        hidr = pd.DataFrame({7: {"volume_maximo": 100.0}}).T
        hidr.index.name = "codigo_usina"
        assert _evaporation_coefficients_mm(_evaporation_effective(hidr), 7, (7,)) == (
            None,
            [],
        )

    def test_flag_codes_reads_uh_evaporacao(self) -> None:
        uh = pd.DataFrame(
            [
                {"codigo_usina": 1, "evaporacao": 1},
                {"codigo_usina": 2, "evaporacao": 0},
                {"codigo_usina": 3, "evaporacao": 1},
            ]
        )
        assert _evaporation_flag_codes(_StubDadger(uh=uh)) == {1, 3}

    def test_flag_codes_absent_column_is_empty(self) -> None:
        assert _evaporation_flag_codes(_StubDadger(uh=pd.DataFrame())) == set()


_ID_MAP = DecompIdMap(
    bus_codes=(1, 2, 3, 4, 11),
    bus_names=("SE", "S", "NE", "N", "FC"),
    hydro_codes=(1, 2, 5),
    thermal_codes=(10, 20),
)


def _calendar():
    hours = [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
    return build_operative_calendar(date(2026, 7, 18), hours)


def _case(dadger: object, hidr: pd.DataFrame | None = None) -> DecompCase:
    """A ``DecompCase`` pre-filled with *dadger*/*hidr* and ``_calendar()``,
    whose stage-0 start date is 2026-07-18."""
    parsed = {"dadger": dadger, "calendar": _calendar()}
    if hidr is not None:
        parsed["hidr"] = hidr
    return make_decomp_case(Path("unused"), **parsed)


def _plant_row(
    name: str,
    sub: int,
    jusante: int,
    vmin: float,
    vmax: float,
    cota: float = 100.0,
    cf: float = 20.0,
) -> dict:
    return {
        "nome_usina": name,
        "submercado": sub,
        "codigo_usina_jusante": jusante,
        "volume_minimo": vmin,
        "volume_maximo": vmax,
        "numero_conjuntos_maquinas": 1,
        "maquinas_conjunto_1": 2,
        "vazao_nominal_conjunto_1": 100.0,
        "potencia_nominal_conjunto_1": 50.0,
        "teif": 0.0,
        "ip": 0.0,
        "a0_volume_cota": cota,
        "a1_volume_cota": 0.0,
        "a2_volume_cota": 0.0,
        "a3_volume_cota": 0.0,
        "a4_volume_cota": 0.0,
        "canal_fuga_medio": cf,
        "produtibilidade_especifica": 0.009,
        "tipo_perda": 0,
        "perdas": 0.0,
    }


def _hidr_frame() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            1: _plant_row("UP_RES", 1, 3, 100.0, 500.0),
            # Plant 3 exists in the registry but is not operated (skipped through).
            3: _plant_row("SKIPPED", 1, 2, 0.0, 0.0),
            2: _plant_row("MID_RES", 2, 0, 50.0, 250.0),
            5: _plant_row("LEAF", 4, 0, 10.0, 10.0),
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _no_override_effective(hidr: pd.DataFrame, n_stages: int = 1) -> EffectiveCadastro:
    """Empty-override view of *hidr*: falls through to the base scalar at
    every stage (outer envelope == base, stage-0 == base), so
    reservoir/initial-storage output equals the base-registry reads.
    """
    return EffectiveCadastro(base=hidr, n_stages=n_stages, stage_varying={})


def _temporal_hidr_frame() -> pd.DataFrame:
    """Single plant, code 1: base ``volume_minimo``/``volume_maximo`` 20.0/100.0."""
    df = pd.DataFrame({1: _plant_row("TEMPORAL", 1, 0, 20.0, 100.0)}).T
    df.index.name = "codigo_usina"
    return df


def _temporal_uh_frame(volume_inicial: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "codigo_usina": 1,
                "volume_inicial": volume_inicial,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
            }
        ]
    )


_TEMPORAL_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1,))


def _raised_envelope_effective() -> EffectiveCadastro:
    """Plant 1: flat ``volume_minimo`` 20.0; ``volume_maximo`` raised to
    250.0 at stage 2 (mirrors the storage-bounds emitter's own fixture) —
    the outer envelope is ``(20.0, 250.0)``, wider than the
    stage-0 ``(20.0, 100.0)`` used for the initial-storage % clamp.
    """
    return EffectiveCadastro(
        base=_temporal_hidr_frame(),
        n_stages=3,
        stage_varying={(1, "volume_maximo"): (100.0, 100.0, 250.0)},
    )


class _StubDadger:
    def __init__(
        self,
        uh: pd.DataFrame | None = None,
        ct: pd.DataFrame | None = None,
        mp: pd.DataFrame | None = None,
        fd: pd.DataFrame | None = None,
        vi: pd.DataFrame | None = None,
        ev: object | None = None,
    ) -> None:
        self._uh, self._ct, self._mp, self._fd = uh, ct, mp, fd
        self._vi = vi
        self.ev = ev

    def uh(self, df: bool = False) -> pd.DataFrame | None:
        return self._uh

    def ct(self, df: bool = False) -> pd.DataFrame | None:
        return self._ct

    def mp(self, df: bool = False) -> pd.DataFrame | None:
        return self._mp

    def fd(self, df: bool = False) -> pd.DataFrame | None:
        return self._fd

    def vi(self, df: bool = False) -> pd.DataFrame | None:
        return self._vi

    def ac(
        self,
        codigo_usina: int | None = None,
        modificacao: type | None = None,
        df: bool = False,
    ) -> pd.DataFrame:
        # No AC machine-configuration overrides on this synthetic stub — every
        # plant here has teif=ip=0.0 anyway, so the AC-adjusted rated capacity
        # (_compute_max_turbined_rated_ac_adjusted) reduces to the plain
        # registry rated sum regardless.
        return pd.DataFrame()


def _uh_frame(ceilings: dict[int, float | None] | None = None) -> pd.DataFrame:
    """The ``UH`` stub; *ceilings* (code -> field 9) adds the
    ``limite_superior_vertimento`` column, blank for any code it omits."""
    rows = [
        {
            "codigo_usina": 1,
            "volume_inicial": 50.0,
            "vazao_defluente_minima": 30.0,
            "volume_morto_inicial": None,
        },
        {
            "codigo_usina": 2,
            "volume_inicial": 100.0,
            "vazao_defluente_minima": None,
            "volume_morto_inicial": None,
        },
        {
            "codigo_usina": 5,
            "volume_inicial": 0.0,
            "vazao_defluente_minima": None,
            "volume_morto_inicial": None,
        },
        # Coupling-only registration: no initial volume.
        {
            "codigo_usina": 99,
            "volume_inicial": None,
            "vazao_defluente_minima": None,
            "volume_morto_inicial": None,
        },
    ]
    frame = pd.DataFrame(rows)
    if ceilings is not None:
        frame["limite_superior_vertimento"] = frame["codigo_usina"].map(ceilings)
    return frame


def _hydros_by_name(uh: pd.DataFrame) -> dict[str, dict]:
    hidr = _hidr_frame()
    doc = convert_hydros(
        _case(_StubDadger(uh=uh), hidr),
        _ID_MAP,
        effective=_no_override_effective(hidr),
        turbine_limits=flat_turbine_limits(_ID_MAP, 3),
    )
    return {h["name"]: h for h in doc["hydros"]}


#: A minimal per-frequency split-plant (Itaipu-shaped) fixture —
#: two identical conjuntos (2 machines x 100 m3/s x 50 MW each), submercado
#: 1 (SE) — so the bus-relocation math reuses the same 100.0 / 0.72 head-free
#: engolimento ratio already pinned for ``UP_RES`` above, just per-conjunto.
_ITAIPU_ID_MAP = DecompIdMap(bus_codes=(1, 2), bus_names=("SE", "S"), hydro_codes=(66,))
_ITAIPU_TURBINE_LIMITS = TurbineLimits(
    {(66, 0): (70.0, 80.0, 75.0), (66, 1): (95.0, 90.0, 85.0)}
)


def _itaipu_hidr_frame() -> pd.DataFrame:
    row = _plant_row("ITAIPU", 1, 0, 100.0, 100.0)
    row["numero_conjuntos_maquinas"] = 2
    row["maquinas_conjunto_2"] = 2
    row["vazao_nominal_conjunto_2"] = 100.0
    row["potencia_nominal_conjunto_2"] = 50.0
    df = pd.DataFrame({66: row}).T
    df.index.name = "codigo_usina"
    return df


def _itaipu_uh_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "codigo_usina": 66,
                "volume_inicial": 100.0,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
            }
        ]
    )


def _itaipu_frequency_frame() -> pd.DataFrame:
    """Shared shape for the ``MP``/``FD`` stub tables: one row per
    ``frequencia`` (50, 60), matching the real registers'
    ``codigo_usina``/``frequencia`` key that :func:`_split_plant_frequencies`
    reads."""
    return pd.DataFrame(
        [
            {"codigo_usina": 66, "frequencia": 50.0},
            {"codigo_usina": 66, "frequencia": 60.0},
        ]
    )


def test_hidr_without_plant_records_is_a_field_parse_error(tmp_path: Path) -> None:
    """An empty ``hidr.dat`` names the file, as ``source-field-parse``."""
    path = tmp_path / "hidr.dat"
    path.write_bytes(b"")

    with (
        pytest.warns(UserWarning),
        pytest.raises(FieldParseError, match="hidr.dat holds no hydro plant") as raised,
    ):
        read_hidr(path)

    assert raised.value.path == str(path)
    assert raised.value.field == "hidr.dat"


def _emitted_group_buses(doc: dict, id_map: DecompIdMap) -> dict[int, tuple[int, ...]]:
    by_id = {hydro["id"]: hydro for hydro in doc["hydros"]}
    return {
        code: tuple(
            group["bus_id"]
            for group in sorted(
                by_id[id_map.hydro_id(code)]["unit_groups"], key=lambda g: g["id"]
            )
        )
        for code in id_map.hydro_codes
    }


class TestConvertHydros:
    def test_registry_entries_and_cascade_skip(self) -> None:
        hidr = _hidr_frame()
        with dx.collect() as collected:
            doc = convert_hydros(
                _case(_StubDadger(uh=_uh_frame()), hidr),
                _ID_MAP,
                effective=_no_override_effective(hidr),
                turbine_limits=TurbineLimits(
                    {
                        (1, 0): (90.0, 120.0, 110.0),
                        (2, 0): (100.0,) * 3,
                        (5, 0): (100.0,) * 3,
                    }
                ),
            )
        hydros = doc["hydros"]
        assert [h["id"] for h in hydros] == [0, 1, 2]

        up = hydros[0]
        assert up["name"] == "UP_RES"
        assert "bus_id" not in up
        assert up["unit_groups"][0]["bus_id"] == 0
        # Plant 1 → 3 (not operated, skipped) → 2 (operated).
        assert up["downstream_id"] == 1
        assert up["reservoir"] == {
            "min_storage_hm3": 100.0,
            "max_storage_hm3": 500.0,
        }
        assert up["outflow"]["min_outflow_m3s"] == 30.0
        # 2 machines × 50 MW, no derating: max_generation_mw stays rated;
        # max_turbined_m3s is the widest turbined-flow limit over the stages.
        assert up["generation"]["max_turbined_m3s"] == 120.0
        assert up["generation"]["max_generation_mw"] == 100.0

        assert hydros[1]["downstream_id"] is None
        (excluded,) = [
            d for d in collected if d.code == "decomp-coupling-only-plants-excluded"
        ]
        assert excluded.severity is Severity.INFO
        assert excluded.table is not None
        assert excluded.table.rows == [[99, ""]]

    def test_unit_groups_present_and_mirror_generation(self, caplog) -> None:
        """Every hydro carries exactly one mirror unit group (novomodelo rule 41)
        and no top-level ``bus_id`` (removed field)."""
        hidr = _hidr_frame()
        with caplog.at_level(
            logging.WARNING, logger="novomodelo_bridge.decomp.converters.hydro.entity"
        ):
            doc = convert_hydros(
                _case(_StubDadger(uh=_uh_frame()), hidr),
                _ID_MAP,
                effective=_no_override_effective(hidr),
                turbine_limits=flat_turbine_limits(_ID_MAP, 3),
            )
        for h in doc["hydros"]:
            assert "bus_id" not in h
            assert len(h["unit_groups"]) == 1
            group = h["unit_groups"][0]
            assert group.keys() == {
                "id",
                "name",
                "bus_id",
                "min_generation_mw",
                "max_generation_mw",
                "min_turbined_m3s",
                "max_turbined_m3s",
            }
            gen = h["generation"]
            assert group["min_generation_mw"] == pytest.approx(gen["min_generation_mw"])
            assert group["max_generation_mw"] == pytest.approx(gen["max_generation_mw"])
            assert group["min_turbined_m3s"] == pytest.approx(gen["min_turbined_m3s"])
            assert group["max_turbined_m3s"] == pytest.approx(gen["max_turbined_m3s"])

    def test_unit_group_buses_are_the_buses_of_the_converted_groups(self) -> None:
        hidr = _hidr_frame()
        case = _case(_StubDadger(uh=_uh_frame()), hidr)
        effective = _no_override_effective(hidr)
        doc = convert_hydros(
            case,
            _ID_MAP,
            effective=effective,
            turbine_limits=flat_turbine_limits(_ID_MAP, 3),
        )

        buses = unit_group_buses(case, _ID_MAP, effective=effective)

        assert buses == _emitted_group_buses(doc, _ID_MAP)
        assert all(len(group_buses) == 1 for group_buses in buses.values())

    def test_initial_storage_formula(self) -> None:
        hidr = _hidr_frame()
        storage = convert_initial_storage(
            _case(_StubDadger(uh=_uh_frame())),
            _ID_MAP,
            effective=_no_override_effective(hidr),
        )
        by_id = {e["hydro_id"]: e["value_hm3"] for e in storage}
        assert by_id[0] == pytest.approx(100.0 + 0.5 * 400.0)
        assert by_id[1] == pytest.approx(250.0)  # 100 %
        assert by_id[2] == pytest.approx(10.0)  # run-of-river, vmin == vmax

    def test_energy_productivity_head(self) -> None:
        hidr = _hidr_frame()
        table = convert_energy_productivity(
            _no_override_effective(hidr), _ID_MAP
        ).to_pandas()
        # Flat cota 100, tailrace 20 → head 80; ρ = 0.009 × 80.
        assert table["equivalent_productivity_mw_per_m3s"].iloc[0] == pytest.approx(
            0.009 * 80.0
        )
        assert table["stage_id"].isna().all()

    def test_production_models_constant(self) -> None:
        doc = convert_production_models(_ID_MAP)
        models = doc["production_models"]
        assert [m["hydro_id"] for m in models] == [0, 1, 2]
        assert all(
            m["stage_ranges"][0]["model"] == "constant_productivity" for m in models
        )

    def test_production_models_merge_equal_stages_into_ranges(self) -> None:
        fpha = {
            "model": "fpha",
            "fpha_config": {"source": "computed", "spillage_fit_max_m3s": 500.0},
            "reference_volume": {"volume_hm3": 10.0},
        }
        code = _ID_MAP.hydro_codes[1]
        doc = convert_production_models(
            _ID_MAP, {code: [outage_stage_model(), outage_stage_model(), fpha, fpha]}
        )
        models = {m["hydro_id"]: m["stage_ranges"] for m in doc["production_models"]}
        assert models[_ID_MAP.hydro_id(code)] == [
            {"start_stage_id": 0, "end_stage_id": 1, **outage_stage_model()},
            {"start_stage_id": 2, "end_stage_id": None, **fpha},
        ]
        assert models[_ID_MAP.hydro_id(_ID_MAP.hydro_codes[0])] == [
            {
                "start_stage_id": 0,
                "end_stage_id": None,
                "model": "constant_productivity",
            }
        ]

    def test_outage_stage_model_is_constant_zero_productivity(self) -> None:
        assert outage_stage_model() == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
        }

    def test_finite_uh_ceiling_writes_spillage_object(self) -> None:
        hydros = _hydros_by_name(_uh_frame({1: 55.0}))

        assert hydros["UP_RES"]["spillage"] == {
            "min_spillage_m3s": None,
            "max_spillage_m3s": 55.0,
        }
        assert "spillage" not in hydros["MID_RES"]

    def test_zero_uh_ceiling_is_kept(self) -> None:
        hydros = _hydros_by_name(_uh_frame({2: 0.0}))

        assert hydros["MID_RES"]["spillage"]["max_spillage_m3s"] == 0.0

    def test_unbounded_uh_ceiling_writes_no_spillage_key(self) -> None:
        blank_and_sentinel = _uh_frame({1: 1.0e21, 2: None})
        for uh in (blank_and_sentinel, _uh_frame()):
            assert all("spillage" not in h for h in _hydros_by_name(uh).values())


_NW_CODE = 20


def _nw_hidr_frame(*, nw_regulation: str = "M") -> pd.DataFrame:
    """Operated plant 10 drains into plant 20 (the ``NW`` plant), which drains
    into operated plant 30."""
    rows = {
        10: _plant_row("UP", 1, 20, 100.0, 500.0),
        20: _plant_row("NWPLANT", 1, 30, 50.0, 250.0),
        30: _plant_row("DOWN", 1, 0, 10.0, 10.0),
    }
    regulation = {10: "M", 20: nw_regulation, 30: "D"}
    df = pd.DataFrame(
        {
            code: {**row, "tipo_regulacao": regulation[code]}
            for code, row in rows.items()
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _nw_uh_frame(nw_volume: float | None = None) -> pd.DataFrame:
    """Plants 10 and 30 are operated; plant 20 is marked ``NW`` and carries a
    minimum outflow no operated plant would."""
    return pd.DataFrame(
        [
            {
                "codigo_usina": code,
                "configuracao_newave": marker,
                "volume_inicial": volume,
                "vazao_defluente_minima": minimum,
                "volume_morto_inicial": None,
            }
            for code, marker, volume, minimum in (
                (10, "", 50.0, 30.0),
                (_NW_CODE, "NW", nw_volume, 40.0),
                (30, "", 100.0, None),
            )
        ]
    )


_NW_RIVER_CODE = 25


def _two_nw_inputs() -> tuple[pd.DataFrame, pd.DataFrame, DecompIdMap]:
    """The ``NW`` fixture with a second ``NW`` plant, run-of-river and with no
    volume, between the ``NW`` reservoir (which carries 60 %) and plant 30."""
    hidr = _nw_hidr_frame()
    hidr.loc[_NW_CODE, "codigo_usina_jusante"] = _NW_RIVER_CODE
    hidr.loc[_NW_RIVER_CODE] = pd.Series(
        {**_plant_row("NWRIVER", 1, 30, 5.0, 9.0), "tipo_regulacao": "D"}
    )
    hidr.loc[_NW_RIVER_CODE, "volume_referencia"] = 7.0
    river = pd.DataFrame(
        [
            {
                "codigo_usina": _NW_RIVER_CODE,
                "configuracao_newave": "NW",
                "volume_inicial": None,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
            }
        ]
    )
    uh = pd.concat([_nw_uh_frame(nw_volume=60.0), river], ignore_index=True)
    id_map = DecompIdMap(
        bus_codes=(1,),
        bus_names=("SE",),
        hydro_codes=(10, _NW_CODE, _NW_RIVER_CODE, 30),
        dormant_hydro_codes=(_NW_CODE, _NW_RIVER_CODE),
    )
    return hidr, uh, id_map


def _vi_frame(*codes: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "codigo_usina": list(codes),
            "duracao": [24.0] * len(codes),
            "vazao_1": [100.0] * len(codes),
        }
    )


def _nw_id_map() -> DecompIdMap:
    return DecompIdMap(
        bus_codes=(1,),
        bus_names=("SE",),
        hydro_codes=(10, _NW_CODE, 30),
        dormant_hydro_codes=(_NW_CODE,),
    )


def _convert_nw_hydros(
    hidr: pd.DataFrame,
    *,
    nw_volume: float | None = None,
    vi: pd.DataFrame | None = None,
) -> dict:
    id_map = _nw_id_map()
    dadger = _StubDadger(uh=_nw_uh_frame(nw_volume), vi=vi)
    return convert_hydros(
        _case(dadger, hidr),
        id_map,
        effective=_no_override_effective(hidr),
        turbine_limits=flat_turbine_limits(id_map, 3),
    )


def _evaporating_hidr() -> pd.DataFrame:
    hidr = _hidr_frame()
    for column in _EVAPORATION_COLUMNS:
        hidr[column] = 10.0
    return hidr


def _evaporating_uh(volume_pct: float) -> pd.DataFrame:
    uh = _uh_frame()
    uh["evaporacao"] = [1, 0, 0, 0]
    uh.loc[uh["codigo_usina"] == 1, "volume_inicial"] = volume_pct
    return uh


def _convert_evaporating_hydros(ev: object | None) -> tuple[dict, list]:
    hidr = _evaporating_hidr()
    dadger = _StubDadger(uh=_evaporating_uh(25.0), ev=ev)
    with dx.collect() as collected:
        doc = convert_hydros(
            _case(dadger, hidr),
            _ID_MAP,
            effective=_no_override_effective(hidr, 3),
            turbine_limits=flat_turbine_limits(_ID_MAP, 3),
        )
    hydros = {h["name"]: h for h in doc["hydros"]}
    return hydros, collected


class TestEvaporationReference:
    """The ``EV`` record's linear model sets the volume each plant's
    evaporation is linearized at; without it DECOMP evaporates outside the LP,
    which the case cannot represent."""

    def test_ini_is_the_initial_storage(self) -> None:
        hydros, collected = _convert_evaporating_hydros(
            SimpleNamespace(modelo=1, volume_referencia="INI")
        )
        # UP_RES: 100 + 25% of (500 - 100) hm³.
        assert hydros["UP_RES"]["evaporation"]["reference_volumes_hm3"] == [200.0] * 12
        assert "evaporation" not in hydros["MID_RES"]
        assert not [d for d in collected if d.code == "decomp-evaporation-outside-lp"]

    def test_med_is_the_middle_of_the_useful_volume(self) -> None:
        hydros, _ = _convert_evaporating_hydros(
            SimpleNamespace(modelo=1, volume_referencia=" MED")
        )
        assert hydros["UP_RES"]["evaporation"]["reference_volumes_hm3"] == [300.0] * 12

    @pytest.mark.parametrize(
        "ev", [None, SimpleNamespace(modelo=0, volume_referencia="")]
    )
    def test_outside_the_lp_keeps_the_default_reference_and_warns(
        self, ev: object | None
    ) -> None:
        hydros, collected = _convert_evaporating_hydros(ev)
        assert hydros["UP_RES"]["evaporation"] == {"coefficients_mm": [10.0] * 12}
        (finding,) = [d for d in collected if d.code == "decomp-evaporation-outside-lp"]
        assert finding.severity is Severity.WARNING
        assert finding.table is not None
        assert finding.table.rows == [[1, "UP_RES"]]

    def test_linear_model_without_a_reference_is_refused(self) -> None:
        with pytest.raises(FieldParseError, match="EV record"):
            _convert_evaporating_hydros(SimpleNamespace(modelo=1, volume_referencia=""))


class TestNwPlants:
    """A ``UH`` plant marked ``NW`` is converted as a hydro that enters after
    the horizon: DECOMP does not operate it, but the boundary cuts price it."""

    def test_nw_plant_enters_after_the_horizon_starting_empty(self) -> None:
        hidr = _nw_hidr_frame()
        id_map = _nw_id_map()
        case = _case(_StubDadger(uh=_nw_uh_frame()), hidr)

        hydros = {
            h["name"]: h
            for h in convert_hydros(
                case,
                id_map,
                effective=_no_override_effective(hidr),
                turbine_limits=flat_turbine_limits(id_map, 3),
            )["hydros"]
        }
        storage = convert_initial_storage(
            case, id_map, effective=_no_override_effective(hidr)
        )

        nw = hydros["NWPLANT"]
        assert nw["id"] == id_map.hydro_id(_NW_CODE)
        assert nw["entry_stage_id"] == len(case.calendar)
        assert nw["operational_start_date"] == case.calendar[-1].end_date.isoformat()
        assert nw["reservoir"] == {"min_storage_hm3": 0.0, "max_storage_hm3": 250.0}
        assert nw["outflow"]["min_outflow_m3s"] == 0.0
        assert nw["generation"]["model"] == "constant_productivity"
        for operated in (hydros["UP"], hydros["DOWN"]):
            assert "entry_stage_id" not in operated
            assert operated["operational_start_date"] == case.start_date.isoformat()
        assert hydros["UP"]["outflow"]["min_outflow_m3s"] == 30.0
        by_id = {e["hydro_id"]: e["value_hm3"] for e in storage}
        assert by_id[nw["id"]] == 0.0
        assert by_id[hydros["UP"]["id"]] == pytest.approx(100.0 + 0.5 * 400.0)
        assert hydros["UP"]["reservoir"]["min_storage_hm3"] == 100.0

    def test_nw_run_of_river_with_a_deck_volume_starts_empty(self) -> None:
        hidr = _nw_hidr_frame(nw_regulation="D")
        hidr.loc[_NW_CODE, "volume_referencia"] = 120.0
        case = _case(_StubDadger(uh=_nw_uh_frame(nw_volume=40.0)), hidr)
        id_map = _nw_id_map()

        storage = convert_initial_storage(
            case, id_map, effective=_no_override_effective(hidr)
        )
        doc = _convert_nw_hydros(hidr, nw_volume=40.0)

        nw_id = id_map.hydro_id(_NW_CODE)
        assert {e["hydro_id"]: e["value_hm3"] for e in storage}[nw_id] == 0.0
        assert doc["hydros"][nw_id]["reservoir"] == {
            "min_storage_hm3": 0.0,
            "max_storage_hm3": 120.0,
        }
        assert doc["hydros"][nw_id]["entry_stage_id"] == len(case.calendar)

    def test_nw_plants_start_empty_and_the_ignored_volume_is_named(self) -> None:
        hidr, uh, id_map = _two_nw_inputs()
        case = _case(_StubDadger(uh=uh), hidr)
        effective = _no_override_effective(hidr)

        with dx.collect() as collected:
            hydros = {
                h["name"]: h
                for h in convert_hydros(
                    case,
                    id_map,
                    effective=effective,
                    turbine_limits=flat_turbine_limits(id_map, 3),
                )["hydros"]
            }
            storage = {
                e["hydro_id"]: e["value_hm3"]
                for e in convert_initial_storage(case, id_map, effective=effective)
            }

        for name, maximum in (("NWPLANT", 250.0), ("NWRIVER", 7.0)):
            assert storage[hydros[name]["id"]] == 0.0
            assert hydros[name]["reservoir"] == {
                "min_storage_hm3": 0.0,
                "max_storage_hm3": maximum,
            }
            assert hydros[name]["entry_stage_id"] == len(case.calendar)
        (ignored,) = [
            d for d in collected if d.code == "decomp-dormant-plant-volume-ignored"
        ]
        assert ignored.severity is Severity.INFO
        assert ignored.table is not None
        assert ignored.table.rows == [[_NW_CODE, "NWPLANT", 60.0, ""]]
        (held,) = [d for d in collected if d.code == "hydro-dormant-storage-held"]
        assert held.severity is Severity.INFO
        assert held.table is not None
        assert held.table.rows == [
            [_NW_CODE, "NWPLANT", 0.0, 50.0],
            [_NW_RIVER_CODE, "NWRIVER", 0.0, 7.0],
        ]

    def test_nw_dead_volume_is_ignored_not_reported_as_unconverted_filling(
        self,
    ) -> None:
        hidr = _nw_hidr_frame()
        uh = _nw_uh_frame()
        uh.loc[uh["codigo_usina"] == _NW_CODE, "volume_morto_inicial"] = 4.5
        case = _case(_StubDadger(uh=uh), hidr)

        with dx.collect() as collected:
            storage = convert_initial_storage(
                case, _nw_id_map(), effective=_no_override_effective(hidr)
            )

        assert {e["hydro_id"]: e["value_hm3"] for e in storage}[
            _nw_id_map().hydro_id(_NW_CODE)
        ] == 0.0
        (ignored,) = collected
        assert ignored.code == "decomp-dormant-plant-volume-ignored"
        assert ignored.table is not None
        assert ignored.table.rows == [[_NW_CODE, "NWPLANT", "", 4.5]]

    def test_nw_plant_without_a_volume_ignores_nothing(self) -> None:
        hidr = _nw_hidr_frame()
        case = _case(_StubDadger(uh=_nw_uh_frame()), hidr)

        with dx.collect() as collected:
            convert_initial_storage(
                case, _nw_id_map(), effective=_no_override_effective(hidr)
            )

        assert list(collected) == []

    def test_nw_plant_whose_minimum_is_already_zero_is_not_reported_as_held(
        self,
    ) -> None:
        hidr = _nw_hidr_frame()
        hidr.loc[_NW_CODE, "volume_minimo"] = 0.0
        id_map = _nw_id_map()
        case = _case(_StubDadger(uh=_nw_uh_frame()), hidr)

        with dx.collect() as collected:
            doc = convert_hydros(
                case,
                id_map,
                effective=_no_override_effective(hidr),
                turbine_limits=flat_turbine_limits(id_map, 3),
            )

        nw = doc["hydros"][id_map.hydro_id(_NW_CODE)]
        assert nw["reservoir"]["min_storage_hm3"] == 0.0
        assert "hydro-dormant-storage-held" not in {d.code for d in collected}

    def test_nw_plant_named_by_a_vi_record_is_not_converted_yet(self) -> None:
        with pytest.raises(
            UnsupportedSourceError, match=r"plant 20 \(NWPLANT\).*VI.*not converted yet"
        ) as raised:
            _convert_nw_hydros(_nw_hidr_frame(), vi=_vi_frame(_NW_CODE))

        assert raised.value.path == "dadger.rvN"
        assert raised.value.field == "VI codigo_usina"

    def test_operated_plant_draining_into_an_nw_plant_converts_and_passes_its_water_downstream(
        self,
    ) -> None:
        doc = _convert_nw_hydros(_nw_hidr_frame())

        by_name = {h["name"]: h for h in doc["hydros"]}
        assert by_name["UP"]["downstream_id"] == by_name["NWPLANT"]["id"]
        assert by_name["NWPLANT"]["downstream_id"] == by_name["DOWN"]["id"]
        assert by_name["NWPLANT"]["entry_stage_id"] == 3
        assert "travel_time_hours" not in by_name["UP"]

    def test_operated_plant_with_a_travel_time_into_an_nw_plant_is_unsupported(
        self,
    ) -> None:
        with pytest.raises(
            UnsupportedSourceError, match=r"plant 10 \(UP\).*VI.*novomodelo refuses"
        ) as raised:
            _convert_nw_hydros(_nw_hidr_frame(), vi=_vi_frame(10))

        assert raised.value.path == "dadger.rvN"
        assert raised.value.field == "VI codigo_usina"

    def test_energy_productivity_lists_only_operated_plants(self) -> None:
        id_map = DecompIdMap(
            bus_codes=(1, 2, 3, 4, 11),
            bus_names=("SE", "S", "NE", "N", "FC"),
            hydro_codes=(1, 2, 5),
            thermal_codes=(10, 20),
            dormant_hydro_codes=(2,),
        )

        table = convert_energy_productivity(
            _no_override_effective(_hidr_frame()), id_map
        ).to_pandas()

        assert table["hydro_id"].tolist() == [0, 2]


class TestItaipuBusRelabel:
    """The per-frequency split plant's 60 Hz unit group (group id 1, the
    ascending-frequency convention pinned by
    :func:`_split_plant_frequencies`) is unconditionally relocated to the
    ``IV`` transshipment bus -- the corridor into Ivaiporã; the 50 Hz group
    (group id 0) stays on the plant's own SE submercado bus, where its HVDC
    Elo delivers directly and the ``carga_ande`` load nets in. Pure/synthetic,
    deck-independent — no ``example/`` read.
    """

    def test_50hz_group_on_se_60hz_group_on_iv(self) -> None:
        hidr = _itaipu_hidr_frame()
        dadger = _StubDadger(
            uh=_itaipu_uh_frame(),
            mp=_itaipu_frequency_frame(),
            fd=_itaipu_frequency_frame(),
        )
        doc = convert_hydros(
            _case(dadger, hidr),
            _ITAIPU_ID_MAP,
            effective=_no_override_effective(hidr),
            turbine_limits=_ITAIPU_TURBINE_LIMITS,
        )
        itaipu = doc["hydros"][0]
        groups = {g["id"]: g for g in itaipu["unit_groups"]}
        assert groups.keys() == {0, 1}
        assert groups[0]["bus_id"] == _ITAIPU_ID_MAP.bus_id(1)  # 50 Hz -> SE
        assert groups[1]["bus_id"] == _ITAIPU_ID_MAP.transhipment_bus_id  # 60 Hz -> IV
        assert groups[0]["bus_id"] != groups[1]["bus_id"]

    def test_unit_group_buses_are_the_buses_of_the_converted_split_groups(
        self,
    ) -> None:
        hidr = _itaipu_hidr_frame()
        dadger = _StubDadger(
            uh=_itaipu_uh_frame(),
            mp=_itaipu_frequency_frame(),
            fd=_itaipu_frequency_frame(),
        )
        case = _case(dadger, hidr)
        effective = _no_override_effective(hidr)
        doc = convert_hydros(
            case,
            _ITAIPU_ID_MAP,
            effective=effective,
            turbine_limits=_ITAIPU_TURBINE_LIMITS,
        )

        buses = unit_group_buses(case, _ITAIPU_ID_MAP, effective=effective)

        assert buses == {
            66: (_ITAIPU_ID_MAP.bus_id(1), _ITAIPU_ID_MAP.transhipment_bus_id)
        }
        assert buses == _emitted_group_buses(doc, _ITAIPU_ID_MAP)

    def test_envelope_unchanged_by_the_relabel(self) -> None:
        """The relabel moves only the 60 Hz group's ``bus_id``: the plant
        envelope is the sum of its two groups', each group's turbined flow its
        own widest turbined-flow limit."""
        hidr = _itaipu_hidr_frame()
        dadger = _StubDadger(
            uh=_itaipu_uh_frame(),
            mp=_itaipu_frequency_frame(),
            fd=_itaipu_frequency_frame(),
        )
        doc = convert_hydros(
            _case(dadger, hidr),
            _ITAIPU_ID_MAP,
            effective=_no_override_effective(hidr),
            turbine_limits=_ITAIPU_TURBINE_LIMITS,
        )
        itaipu = doc["hydros"][0]
        gen = itaipu["generation"]
        groups = itaipu["unit_groups"]

        expected_generation = 2 * 100.0
        expected_turbined = 80.0 + 95.0
        assert gen["max_generation_mw"] == pytest.approx(expected_generation)
        assert gen["max_turbined_m3s"] == pytest.approx(expected_turbined)
        assert sum(g["max_generation_mw"] for g in groups) == pytest.approx(
            gen["max_generation_mw"]
        )
        assert sum(g["max_turbined_m3s"] for g in groups) == pytest.approx(
            gen["max_turbined_m3s"]
        )

    def test_bus_count_mismatch_raises(self) -> None:
        """A mis-wired split (fewer/more per-group buses than frequencies)
        must fail loud, not silently colocate the groups."""
        hidr = _itaipu_hidr_frame()
        hreg = hidr.loc[66]
        with pytest.raises(
            ValueError,
            match="plant 66: 2 split frequencies but 1 per-group buses were supplied",
        ):
            _build_split_unit_groups(
                hreg,
                66,
                "ITAIPU",
                [0],
                [50.0, 60.0],
                _no_override_effective(hidr),
                _ITAIPU_TURBINE_LIMITS,
            )


def test_hydro_module_doc_points_unconverted_families_at_check_decomp() -> None:
    """The module docstring names ``VI`` travel time as converted and the
    unconverted evaporation/tailrace families (``COTVAZ``/``COTARE``/``COFEVA``),
    pointing at ``check decomp`` for their per-deck coverage. The
    head/productivity ``AC`` family (``PROESP``/``PERHID``/``JUSMED``/``COTVOL``)
    has a live consumer (``_equivalent_productivity_mw_per_m3s``) and is not
    listed.
    """
    import novomodelo_bridge.decomp.converters.hydro as hydro_module

    docstring = hydro_module.__doc__
    assert docstring is not None
    for mnemonic in ("PROESP", "PERHID", "JUSMED", "COTVOL"):
        assert mnemonic not in docstring
    for marker in ("``VI``", "COTVAZ", "COTARE", "COFEVA"):
        assert marker in docstring
    assert "check decomp" in docstring


class TestEffectiveCadastroSourcing:
    """The entity ``reservoir`` block and the initial-storage
    start volume are sourced from the per-stage-effective cadastro layer.
    """

    def test_no_override_matches_the_base_registry_reads(self) -> None:
        """An ``EffectiveCadastro`` with no stage-varying volumes reduces to
        the base registry scalars everywhere, so the reservoir block and the
        initial storage volume equal the base-registry reads."""
        hidr = _temporal_hidr_frame()
        effective = _no_override_effective(hidr)
        uh = _temporal_uh_frame(volume_inicial=50.0)

        doc = convert_hydros(
            _case(_StubDadger(uh=uh), hidr),
            _TEMPORAL_ID_MAP,
            effective=effective,
            turbine_limits=flat_turbine_limits(_TEMPORAL_ID_MAP, 3),
        )
        assert doc["hydros"][0]["reservoir"] == {
            "min_storage_hm3": 20.0,
            "max_storage_hm3": 100.0,
        }

        storage = convert_initial_storage(
            _case(_StubDadger(uh=uh)), _TEMPORAL_ID_MAP, effective=effective
        )
        assert storage[0]["value_hm3"] == pytest.approx(20.0 + 0.5 * (100.0 - 20.0))

    def test_reservoir_block_is_the_outer_envelope_not_the_stage_zero_value(
        self,
    ) -> None:
        """A temporal ``VOLMAX`` raise widens the entity ``reservoir`` block
        to the outer envelope, so per-stage bound rows always
        sit inside it."""
        effective = _raised_envelope_effective()
        hidr = _temporal_hidr_frame()
        uh = _temporal_uh_frame(volume_inicial=50.0)

        doc = convert_hydros(
            _case(_StubDadger(uh=uh), hidr),
            _TEMPORAL_ID_MAP,
            effective=effective,
            turbine_limits=flat_turbine_limits(_TEMPORAL_ID_MAP, 3),
        )
        reservoir = doc["hydros"][0]["reservoir"]
        assert reservoir["max_storage_hm3"] == 250.0
        assert reservoir["min_storage_hm3"] == 20.0

    def test_initial_storage_uses_stage_zero_not_the_raised_envelope(self) -> None:
        """``volume_inicial`` is a percentage of the *initial stage's*
        useful volume — a later-stage ``VOLMAX`` raise must not leak into the
        start volume."""
        effective = _raised_envelope_effective()
        uh = _temporal_uh_frame(volume_inicial=50.0)

        storage = convert_initial_storage(
            _case(_StubDadger(uh=uh)), _TEMPORAL_ID_MAP, effective=effective
        )
        assert storage[0]["value_hm3"] == pytest.approx(60.0)


def _ct_frame() -> pd.DataFrame:
    def row(code, name, estagio, cvu, disp, inflex):
        return {
            "codigo_submercado": 1,
            "codigo_usina": code,
            "estagio": estagio,
            "nome_usina": name,
            "cvu_1": cvu,
            "cvu_2": cvu,
            "cvu_3": cvu,
            "disponibilidade_1": disp[0],
            "disponibilidade_2": disp[1],
            "disponibilidade_3": disp[2],
            "inflexibilidade_1": inflex,
            "inflexibilidade_2": inflex,
            "inflexibilidade_3": inflex,
        }

    return pd.DataFrame(
        [
            # Plant 10: per-block spread on availability; declares stages 1 and 3.
            row(10, "SPREAD", 1, 100.0, (400.0, 300.0, 200.0), 0.0),
            row(10, "SPREAD", 3, 120.0, (400.0, 300.0, 200.0), 0.0),
            # Plant 20: flat, stage 1 only (stages 2-3 inherit).
            row(20, "FLAT", 1, 50.0, (640.0, 640.0, 640.0), 640.0),
        ]
    )


class TestConvertThermals:
    def test_registry_and_bounds(self) -> None:
        case = _case(_StubDadger(ct=_ct_frame()))
        doc = convert_thermals(case, _ID_MAP)
        thermals = doc["thermals"]
        assert [t["id"] for t in thermals] == [0, 1]
        spread_expected = (400.0 * 15 + 300.0 * 64 + 200.0 * 89) / 168.0
        assert thermals[0]["generation"]["max_mw"] == pytest.approx(spread_expected)
        assert thermals[1]["cost_per_mwh"] == pytest.approx(50.0)
        assert thermals[1]["generation"]["min_mw"] == pytest.approx(640.0)

        bounds = convert_thermal_bounds(case, _ID_MAP)
        generation = bounds.generation
        cost = bounds.cost.to_pandas()

        base = [c for c in generation if c.block_id is None]
        overrides = [c for c in generation if c.block_id is not None]
        # Plant 20 (FLAT, thermal_id=1) is block-uniform on every stage: one
        # base contribution per stage. Plant 10 (SPREAD, thermal_id=0) is
        # non-uniform on every stage: no base contribution at all, per-block
        # only — never both (the replace-vs-intersect discipline).
        assert len(base) == 1 * 3  # one base contribution per (FLAT, stage)
        assert {c.entity_id for c in base} == {1}

        flat = [c for c in base if c.entity_id == 1]
        assert {c.upper for c in flat} == {640.0}

        cost_by_cell = {
            (int(row.thermal_id), int(row.stage_id)): row.cost_per_mwh
            for row in cost.itertuples()
        }
        assert cost_by_cell[(0, 1)] == pytest.approx(100.0)  # inherited
        assert cost_by_cell[(0, 2)] == pytest.approx(120.0)

        # Plant 10's availability varies by block on every stage (its own
        # declarations at stage 1 and 3, plus stage 2 inheriting stage 1) —
        # one per-block contribution per (stage, block), inflexibilidade
        # flat at 0.0.
        spread_overrides = [c for c in overrides if c.entity_id == 0]
        assert len(spread_overrides) == 3 * 3
        assert {c.upper for c in spread_overrides} == {400.0, 300.0, 200.0}
        assert {c.lower for c in spread_overrides} == {0.0}

    def test_differing_cvus_write_block_rows_and_keep_the_stage_one_registry_mean(
        self,
    ) -> None:
        ct = _ct_frame()
        ct.loc[ct["codigo_usina"] == 20, ["cvu_1", "cvu_2", "cvu_3"]] = [
            [40.0, 50.0, 60.0]
        ]
        case = _case(_StubDadger(ct=ct))
        plant_10 = _ID_MAP.thermal_id(10)
        plant_20 = _ID_MAP.thermal_id(20)

        cost_rows = convert_thermal_bounds(case, _ID_MAP).cost.to_pylist()
        cost = {
            (row["thermal_id"], row["stage_id"], row["block_id"]): row["cost_per_mwh"]
            for row in cost_rows
        }
        for stage in case.calendar:
            hours = stage.block_hours
            assert [cost[(plant_20, stage.index, b)] for b in range(3)] == [
                40.0,
                50.0,
                60.0,
            ]
            assert cost[(plant_20, stage.index, None)] == pytest.approx(
                (40.0 * hours[0] + 50.0 * hours[1] + 60.0 * hours[2]) / sum(hours)
            )
        assert all(
            row["block_id"] is None
            for row in cost_rows
            if row["thermal_id"] == plant_10
        )

        thermals = {t["id"]: t for t in convert_thermals(case, _ID_MAP)["thermals"]}
        assert thermals[plant_20]["cost_per_mwh"] == pytest.approx(9140.0 / 168.0)

    def test_missing_stage_one_raises(self) -> None:
        ct = _ct_frame()
        ct.loc[ct["codigo_usina"] == 20, "estagio"] = 2
        with pytest.raises(ValueError, match="stage 1"):
            convert_thermals(_case(_StubDadger(ct=ct)), _ID_MAP)


def test_ct_submarkets_gathers_each_number_s_subsystems() -> None:
    """Two CT plants of different subsystems can share a number."""
    ct = _ct_frame()
    ct.loc[2, "codigo_submercado"] = 3
    ct.loc[len(ct)] = {**ct.loc[2], "codigo_usina": 10}

    assert ct_submarkets(cast("Dadger", _StubDadger(ct=ct))) == {
        10: frozenset({1, 3}),
        20: frozenset({3}),
    }
    assert ct_submarkets(cast("Dadger", _StubDadger())) == {}
