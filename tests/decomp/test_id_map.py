"""Tests for the deterministic entity-id map (``decomp/id_map.py``).

Tier 1 — pure Python; a duck-typed stub deck exercises the ``from_dadger``
parse boundary with no ``idecomp``/``novomodelo`` import.
"""

from __future__ import annotations

import pandas as pd
import pytest

from novomodelo_bridge.core.case_identity import EntityNames, pair_by_name
from novomodelo_bridge.core.errors import (
    FieldParseError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap


class _NoSbDadger:
    """A stub deck whose ``SB`` register is absent — the only accessor
    ``from_dadger`` reaches before the raise."""

    def sb(self, df: bool = True) -> None:
        return None

    def uh(self, df: bool = True) -> None:
        return None

    def ct(self, df: bool = True) -> None:
        return None


class TestFromDadgerSbBoundary:
    def test_no_sb_records_raises_field_parse_error(self) -> None:
        with pytest.raises(FieldParseError) as exc_info:
            DecompIdMap.from_dadger(_NoSbDadger())

        exc = exc_info.value
        assert exc.field == "SB register"
        assert exc.path is None
        assert exc.row is None
        assert "SB records" in str(exc)
        assert not isinstance(exc, ValueError)

    def test_diagnostic_from_the_raised_error_is_source_field_parse(self) -> None:
        with pytest.raises(FieldParseError) as exc_info:
            DecompIdMap.from_dadger(_NoSbDadger())

        diag = diagnostic_from_exception(exc_info.value, context="Conversion")
        assert diag.code == "source-field-parse"
        assert "field: SB register" in diag.notes
        assert diag.remediation is not None


class _UhDadger:
    """A stub deck with one subsystem and operated and coupling-only ``UH``
    rows: plants 1 and 156 carry an initial volume, 46 and 134 do not."""

    def sb(self, df: bool = True) -> pd.DataFrame:
        return pd.DataFrame({"codigo_submercado": [1], "nome_submercado": ["SE"]})

    def uh(self, df: bool = True) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "codigo_usina": [156, 46, 1, 134],
                "volume_inicial": [94.71, None, 96.13, None],
            }
        )

    def ct(self, df: bool = True) -> None:
        return None


def test_from_dadger_keeps_the_uh_rows_without_initial_volume_apart() -> None:
    id_map = DecompIdMap.from_dadger(_UhDadger())

    assert id_map.hydro_codes == (1, 156)
    assert id_map.coupling_only_codes == (46, 134)
    with pytest.raises(KeyError):
        id_map.hydro_id(46)


class _NwDadger:
    """A stub deck whose ``UH`` rows are: 5 operated, 3 ``NW`` with no volume,
    4 coupling-only, and 2 ``NW`` with a volume of 0.0."""

    def sb(self, df: bool = True) -> pd.DataFrame:
        return pd.DataFrame({"codigo_submercado": [1], "nome_submercado": ["SE"]})

    def uh(self, df: bool = True) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "codigo_usina": [5, 3, 4, 2],
                "configuracao_newave": ["", "NW", "", "NW"],
                "volume_inicial": [94.7, None, None, 0.0],
            }
        )

    def ct(self, df: bool = True) -> None:
        return None


class TestNwPlants:
    def test_nw_rows_take_their_code_as_id_like_the_operated_ones(self) -> None:
        id_map = DecompIdMap.from_dadger(_NwDadger())

        assert id_map.hydro_codes == (2, 3, 5)
        assert id_map.hydro_ids == (2, 3, 5)
        assert id_map.hydro_id(5) == 5
        assert id_map.hydro_id(3) == 3
        assert id_map.hydro_code(3) == 3
        assert id_map.dormant_hydro_codes == (2, 3)
        assert id_map.operated_hydro_codes == (5,)
        assert id_map.coupling_only_codes == (4,)

    def test_dormant_codes_outside_the_hydro_codes_raise(self) -> None:
        with pytest.raises(ValueError, match="dormant"):
            DecompIdMap(
                bus_codes=(1,),
                bus_names=("SE",),
                hydro_codes=(1, 2),
                dormant_hydro_codes=(3,),
            )

    def test_dormant_codes_that_are_not_ascending_raise(self) -> None:
        with pytest.raises(ValueError, match="dormant"):
            DecompIdMap(
                bus_codes=(1,),
                bus_names=("SE",),
                hydro_codes=(1, 2),
                dormant_hydro_codes=(2, 1),
            )

    def test_dormant_codes_that_are_coupling_only_raise(self) -> None:
        with pytest.raises(ValueError, match="dormant"):
            DecompIdMap(
                bus_codes=(1,),
                bus_names=("SE",),
                hydro_codes=(1, 2),
                coupling_only_codes=(2,),
                dormant_hydro_codes=(2,),
            )

    def test_idle_hydro_codes_are_the_coupling_only_and_nw_codes(self) -> None:
        id_map = DecompIdMap.from_dadger(_NwDadger())

        assert id_map.idle_hydro_codes == (2, 3, 4)


class _CodedDadger:
    """A stub deck with the subsystems and ``UH`` rows given by the caller."""

    def __init__(
        self, sb_codes: tuple[int, ...], uh_codes: tuple[int, ...] = (), volume=50.0
    ) -> None:
        self._sb_codes = sb_codes
        self._uh_codes = uh_codes
        self._volume = volume

    def sb(self, df: bool = True) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "codigo_submercado": list(self._sb_codes),
                "nome_submercado": [f"SB{code}" for code in self._sb_codes],
            }
        )

    def uh(self, df: bool = True) -> pd.DataFrame | None:
        if not self._uh_codes:
            return None
        return pd.DataFrame(
            {
                "codigo_usina": list(self._uh_codes),
                "volume_inicial": [self._volume] * len(self._uh_codes),
            }
        )

    def ct(self, df: bool = True) -> None:
        return None


class TestTranshipmentBusAndReservedCodes:
    def test_the_transhipment_bus_is_6_and_sits_among_the_bus_ids_in_order(
        self,
    ) -> None:
        id_map = DecompIdMap.from_dadger(_CodedDadger((4, 7)))

        assert id_map.transhipment_bus_id == 6
        assert id_map.bus_ids == (4, 6, 7)
        assert id_map.declared_bus_ids == (4, 7)
        assert id_map.bus_id_by_name("IV") == 6
        assert id_map.bus_name(6) == "IV"

    def test_a_deck_declaring_subsystem_6_is_refused(self) -> None:
        with pytest.raises(UnsupportedSourceError, match="subsystem 6") as raised:
            DecompIdMap.from_dadger(_CodedDadger((1, 6)))

        assert raised.value.field == "SB codigo_submercado"
        assert raised.value.path == "dadger.rvN"
        assert "not converted yet" in str(raised.value)

    def test_a_deck_declaring_subsystem_99_converts(self) -> None:
        assert DecompIdMap.from_dadger(_CodedDadger((1, 99))).bus_ids == (1, 6, 99)

    def test_a_deck_whose_uh_converts_a_hydro_coded_1000_or_above_is_refused(
        self,
    ) -> None:
        with pytest.raises(UnsupportedSourceError, match=r"\[1000\]") as raised:
            DecompIdMap.from_dadger(_CodedDadger((1,), uh_codes=(5, 1000)))

        assert raised.value.field == "UH"

    def test_a_coupling_only_uh_row_coded_1000_or_above_is_not_converted_so_not_refused(
        self,
    ) -> None:
        id_map = DecompIdMap.from_dadger(
            _CodedDadger((1,), uh_codes=(5, 1000), volume=None)
        )

        assert id_map.hydro_codes == ()
        assert id_map.coupling_only_codes == (5, 1000)


class TestIdsOutsideTheCase:
    _ID_MAP = DecompIdMap(
        bus_codes=(1, 2),
        bus_names=("SE", "S"),
        hydro_codes=(5,),
        thermal_codes=(7,),
    )

    def test_hydro_code_of_an_id_the_deck_does_not_convert_raises(self) -> None:
        assert self._ID_MAP.hydro_code(5) == 5
        with pytest.raises(KeyError, match="unknown hydro id 6"):
            self._ID_MAP.hydro_code(6)

    def test_thermal_code_of_an_id_the_deck_does_not_convert_raises(self) -> None:
        assert self._ID_MAP.thermal_code(7) == 7
        with pytest.raises(KeyError, match="unknown thermal id 5"):
            self._ID_MAP.thermal_code(5)

    def test_bus_name_of_an_id_the_deck_does_not_declare_raises(self) -> None:
        assert self._ID_MAP.bus_name(2) == "S"
        with pytest.raises(KeyError, match="unknown bus id 3"):
            self._ID_MAP.bus_name(3)


class TestCaseNumberedByPosition:
    """Paired with a case numbered by position, the map answers that case's ids."""

    _ID_MAP = DecompIdMap(
        bus_codes=(1, 2, 11),
        bus_names=("SE", "S", "FC"),
        hydro_codes=(6, 275),
        thermal_codes=(1, 13),
    ).with_case_ids(
        pair_by_name(
            EntityNames(
                hydros={6: "FURNAS", 275: "TUCURUI"},
                thermals={1: "ANGRA 1", 13: "ANGRA 2"},
                buses={1: "SE", 2: "S", 11: "FC", 6: "IV"},
            ),
            EntityNames(
                hydros={0: "FURNAS", 1: "TUCURUI"},
                thermals={0: "ANGRA 1", 1: "ANGRA 2"},
                buses={0: "SE", 1: "S", 2: "FC", 3: "IV"},
            ),
        )
    )

    def test_codes_turn_into_the_case_ids(self) -> None:
        assert self._ID_MAP.hydro_ids == (0, 1)
        assert self._ID_MAP.thermal_id(13) == 1
        assert self._ID_MAP.declared_bus_ids == (0, 1, 2)
        assert self._ID_MAP.transhipment_bus_id == 3
        assert self._ID_MAP.bus_ids == (0, 1, 2, 3)

    def test_case_ids_turn_back_into_the_codes(self) -> None:
        assert self._ID_MAP.hydro_code(1) == 275
        assert self._ID_MAP.thermal_code(0) == 1
        assert self._ID_MAP.bus_name(2) == "FC"
        assert self._ID_MAP.bus_name(3) == "IV"
        assert self._ID_MAP.bus_id_by_name("IV") == 3

    def test_a_deck_code_the_case_moved_is_no_case_id(self) -> None:
        with pytest.raises(KeyError, match="unknown hydro id 6"):
            self._ID_MAP.hydro_code(6)
        with pytest.raises(KeyError, match="unknown thermal id 13"):
            self._ID_MAP.thermal_code(13)
