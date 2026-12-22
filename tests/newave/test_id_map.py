"""Unit tests for the source model id-map builder."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pandas as pd
import pytest

from novomodelo_bridge.core.case_identity import EntityNames, pair_by_name
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files
from tests.newave.conftest import (
    _hydro_case,
    _make_confhd_df,
    _make_deficit_df,
    _make_sistema_mock,
    _make_thermal_dger,
    _thermal_readers,
)


class TestNewaveIdMap:
    def test_bus_id_is_the_subsystem_code(self) -> None:
        id_map = NewaveIdMap(
            subsystem_ids=[3, 1, 4, 2],
            hydro_codes=[],
            thermal_codes=[],
        )
        assert [id_map.bus_id(code) for code in (1, 2, 3, 4)] == [1, 2, 3, 4]

    def test_hydro_id_is_the_plant_code(self) -> None:
        # A plant keeps its codigo_usina as id whatever order the codes come in.
        id_map = NewaveIdMap(
            subsystem_ids=[],
            hydro_codes=[10, 5, 20],
            thermal_codes=[],
        )
        assert [id_map.hydro_id(code) for code in (5, 10, 20)] == [5, 10, 20]

    def test_thermal_id_is_the_plant_code(self) -> None:
        id_map = NewaveIdMap(
            subsystem_ids=[],
            hydro_codes=[],
            thermal_codes=[7, 3, 15],
        )
        assert [id_map.thermal_id(code) for code in (3, 7, 15)] == [3, 7, 15]

    def test_unknown_key_raises_key_error(self) -> None:
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[1], thermal_codes=[1])
        with pytest.raises(KeyError):
            id_map.bus_id(99)
        with pytest.raises(KeyError):
            id_map.hydro_id(99)
        with pytest.raises(KeyError):
            id_map.thermal_id(99)

    def test_all_hydro_codes_in_novomodelo_id_order(self) -> None:
        # Novomodelo-ID order is ascending codigo_usina, regardless of input order.
        id_map = NewaveIdMap(
            subsystem_ids=[], hydro_codes=[30, 10, 20], thermal_codes=[]
        )
        assert id_map.all_hydro_codes == [10, 20, 30]

    def test_paired_with_a_case_numbered_by_position_answers_its_ids(self) -> None:
        deck = NewaveIdMap(
            subsystem_ids=[11, 1, 2], hydro_codes=[275, 6], thermal_codes=[86]
        )
        ids = pair_by_name(
            EntityNames(
                hydros={6: "FURNAS", 275: "TUCURUI"},
                thermals={86: "ST.CRUZ NOVA"},
                buses={1: "SUDESTE", 2: "SUL", 11: "NOFICT1"},
            ),
            EntityNames(
                hydros={0: "FURNAS", 1: "TUCURUI"},
                thermals={0: "ST.CRUZ NOVA"},
                buses={0: "SUDESTE", 1: "SUL", 2: "NOFICT1"},
            ),
        )

        id_map = deck.with_case_ids(ids)

        assert [id_map.hydro_id(code) for code in (6, 275)] == [0, 1]
        assert id_map.thermal_id(86) == 0
        assert [id_map.bus_id(code) for code in (1, 2, 11)] == [0, 1, 2]
        assert id_map.all_hydro_codes == [6, 275]
        assert id_map.all_bus_ids == [1, 2, 11]

    def test_deterministic_regardless_of_input_order(self) -> None:
        a = NewaveIdMap(subsystem_ids=[2, 1, 3], hydro_codes=[], thermal_codes=[])
        b = NewaveIdMap(subsystem_ids=[3, 1, 2], hydro_codes=[], thermal_codes=[])
        assert a.bus_id(1) == b.bus_id(1)
        assert a.bus_id(2) == b.bus_id(2)
        assert a.bus_id(3) == b.bus_id(3)


# ---------------------------------------------------------------------------
# Cross-reference consistency
# ---------------------------------------------------------------------------


class TestCrossReferenceConsistency:
    """Verify bus_id values in hydros and thermals match the buses output."""

    def test_all_bus_ids_are_valid(self, tmp_path) -> None:
        hydro_case = _hydro_case(tmp_path)

        conft, clast, term = _thermal_readers()
        nw_files = make_nw_files(tmp_path)
        thermal_case = make_case(
            nw_files, conft=conft, clast=clast, term=term, dger=_make_thermal_dger()
        )

        from novomodelo_bridge.newave.converters.hydro import convert_hydros
        from novomodelo_bridge.newave.converters.network import convert_buses
        from novomodelo_bridge.newave.converters.thermal import convert_thermals

        # Use a shared id_map that covers both subsystems and all plants.
        id_map = NewaveIdMap(
            subsystem_ids=[1, 2, 99],
            hydro_codes=[1, 2],
            thermal_codes=[10, 20, 30],
        )

        buses_result = convert_buses(
            make_case(nw_files, sistema=_make_sistema_mock()),
            id_map,
            reference_load_mw={1: 2000.0, 2: 1000.0, 99: 0.0},
        )
        hydros_result = convert_hydros(hydro_case, id_map)
        thermals_result = convert_thermals(thermal_case, id_map)

        valid_bus_ids = {b["id"] for b in buses_result["buses"]}

        for h in hydros_result["hydros"]:
            group_bus_id = h["unit_groups"][0]["bus_id"]
            assert group_bus_id in valid_bus_ids, (
                f"Hydro '{h['name']}' has unit_groups[0].bus_id={group_bus_id}"
                " not in buses"
            )

        for t in thermals_result["thermals"]:
            assert t["bus_id"] in valid_bus_ids, (
                f"Thermal '{t['name']}' has bus_id={t['bus_id']} not in buses"
            )

    def test_downstream_ids_are_valid(self, tmp_path) -> None:
        case = _hydro_case(tmp_path)
        from novomodelo_bridge.newave.converters.hydro import convert_hydros

        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[1, 2], thermal_codes=[])
        result = convert_hydros(case, id_map)
        valid_hydro_ids = {h["id"] for h in result["hydros"]}

        for h in result["hydros"]:
            ds = h.get("downstream_id")
            if ds is not None:
                assert ds in valid_hydro_ids, (
                    f"Hydro '{h['name']}' has downstream_id={ds} not in hydros"
                )


# ---------------------------------------------------------------------------
# id-map fictitious plant filtering
# ---------------------------------------------------------------------------


def _make_confhd_df_with_fict() -> pd.DataFrame:
    """Four plants: two real, two fictitious accounting twins.

    Each fictitious plant (ρ=0) shares its real twin's posto — the structural
    fictitious signature: ``FICT.SERRA M`` on posto 1 with ``USINA_A`` (ρ>0),
    ``FICT.CAMPO G`` on posto 3 with ``USINA_B`` (ρ>0).
    """
    return pd.DataFrame(
        {
            "codigo_usina": [1, 2, 3, 4],
            "nome_usina": ["USINA_A", "FICT.SERRA M", "USINA_B", "FICT.CAMPO G"],
            "posto": [1, 1, 3, 3],
            "codigo_usina_jusante": [pd.NA, pd.NA, 1, 2],
            "ree": [1, 1, 1, 1],
            "volume_inicial_percentual": [50.0, 60.0, 70.0, 80.0],
            "usina_existente": ["EX", "EX", "EX", "EX"],
            "usina_modificada": [0, 0, 0, 0],
        }
    )


def _fict_cadastro(rho: dict[int, float]) -> pd.DataFrame:
    """Minimal Hidr.cadastro: produtibilidade_especifica per code (for the
    structural fictitious test in id-map builds)."""
    return pd.DataFrame(
        [{"codigo_usina": c, "produtibilidade_especifica": r} for c, r in rho.items()]
    ).set_index("codigo_usina")


def _build_from_frames(
    confhd_df: pd.DataFrame,
    cadastro: pd.DataFrame,
    deficit_df: pd.DataFrame | None = None,
) -> NewaveIdMap:
    """Build the id map from in-memory frames with the structural fictitious set."""
    from novomodelo_bridge.newave.id_map import build_id_map_from_readers
    from novomodelo_bridge.newave.plants import fictitious_codes

    confhd = MagicMock(usinas=confhd_df)
    conft = MagicMock(usinas=pd.DataFrame({"codigo_usina": []}))
    sistema = MagicMock(custo_deficit=deficit_df)
    ree_file = MagicMock(rees=None)
    fictitious = fictitious_codes(
        confhd_df, cadastro, pumping_related_codes=frozenset(), exph_df=None
    )
    return build_id_map_from_readers(
        confhd, conft, sistema, ree_file, fictitious=fictitious, displaced={}
    )


class TestBuildIdMap:
    """Unit tests for ``build_id_map_from_readers`` fictitious-plant filtering."""

    def test_excludes_fictitious_plants(self) -> None:
        """FICT. plants must be absent from id_map.all_hydro_codes."""
        # Real twins generate; FICT plants have ρ=0 and share their posto →
        # structurally fictitious, so codes 2 and 4 are excluded.
        id_map = _build_from_frames(
            _make_confhd_df_with_fict(),
            _fict_cadastro({1: 0.01, 2: 0.0, 3: 0.01, 4: 0.0}),
        )

        # Only the two non-fictitious plants must appear.
        assert 1 in id_map.all_hydro_codes
        assert 3 in id_map.all_hydro_codes
        assert 2 not in id_map.all_hydro_codes, "FICT.SERRA M must be excluded"
        assert 4 not in id_map.all_hydro_codes, "FICT.CAMPO G must be excluded"
        assert len(id_map.all_hydro_codes) == 2

    def test_count_excludes_fict_plants(self) -> None:
        """15 fictitious twins among 160 existing -> 145 hydro codes in id_map.

        Each fictitious plant (ρ=0) shares a real generator's posto; the real
        plants get unique generating postos.
        """
        n_real, n_fict = 145, 15
        rho: dict[int, float] = {}
        rows = []
        for i in range(1, n_real + n_fict + 1):
            if i > n_real:
                # Fictitious twin: ρ=0, shares the posto of real plant (i - n_real).
                name, posto, r = f"FICT.PLANT_{i}", i - n_real, 0.0
            else:
                name, posto, r = f"PLANT_{i}", i, 0.01
            rho[i] = r
            rows.append(
                {
                    "codigo_usina": i,
                    "nome_usina": name,
                    "posto": posto,
                    "codigo_usina_jusante": pd.NA,
                    "ree": 1,
                    "volume_inicial_percentual": 50.0,
                    "usina_existente": "EX",
                }
            )
        id_map = _build_from_frames(pd.DataFrame(rows), _fict_cadastro(rho))
        assert len(id_map.all_hydro_codes) == n_real

    @pytest.mark.parametrize("real_fills", [True, False])
    def test_warns_only_when_a_filling_twin_stands_for_a_plant_left_out(
        self, real_fills: bool
    ) -> None:
        from novomodelo_bridge.core.diagnostics import Severity, collect
        from novomodelo_bridge.newave.id_map import build_id_map_from_readers
        from novomodelo_bridge.newave.plants import displaced_fictitious

        confhd_df = _make_confhd_df_with_fict().iloc[:2].copy()
        confhd_df["usina_existente"] = "NE"
        exph_df = pd.DataFrame(
            {
                "codigo_usina": [2, 1],
                "data_inicio_enchimento": pd.to_datetime(
                    ["2036-03-01", "2036-03-01" if real_fills else None]
                ),
            }
        )

        fictitious = frozenset({2})
        displaced = displaced_fictitious(
            confhd_df,
            _fict_cadastro({1: 0.01, 2: 0.0}),
            fictitious=fictitious,
            exph_df=exph_df,
        )

        with collect() as found:
            id_map = build_id_map_from_readers(
                MagicMock(usinas=confhd_df),
                MagicMock(usinas=pd.DataFrame({"codigo_usina": []})),
                MagicMock(custo_deficit=None),
                MagicMock(rees=None),
                fictitious=fictitious,
                displaced=displaced,
                exph=MagicMock(expansoes=exph_df),
            )

        assert list(id_map.all_hydro_codes) == ([1] if real_fills else [])
        warned = [d for d in found if d.code == "fictitious-plant-twin-not-converted"]
        assert len(warned) == (0 if real_fills else 1)
        for diagnostic in warned:
            assert diagnostic.severity is Severity.WARNING
            assert diagnostic.table is not None
            assert [list(row) for row in diagnostic.table.rows] == [
                [2, "FICT.SERRA M", 1, "USINA_A"]
            ]

    def test_refuses_a_hydro_plant_coded_in_the_auxiliary_range(self) -> None:
        """A plant coded 1000 or above would read as an auxiliary coupling plant."""
        from novomodelo_bridge.core.errors import UnsupportedSourceError

        confhd_df = _make_confhd_df()
        confhd_df.loc[1, "codigo_usina"] = 1000
        confhd_df["codigo_usina_jusante"] = [pd.NA, pd.NA]

        with pytest.raises(UnsupportedSourceError, match="not converted yet") as caught:
            _build_from_frames(confhd_df, pd.DataFrame())

        assert "confhd.dat" in str(caught.value)
        assert "[1000]" in str(caught.value)

    def test_no_fictitious_plants_proceeds_normally(self) -> None:
        """When no FICT. plants exist, all existing plants are included."""
        # Standard two-plant fixture, no FICT.
        id_map = _build_from_frames(_make_confhd_df(), pd.DataFrame())

        assert 1 in id_map.all_hydro_codes
        assert 2 in id_map.all_hydro_codes


def _deficit_with_unreadable_code(unreadable: float | None) -> pd.DataFrame:
    deficit = _make_deficit_df(n_patamares=2).astype({"codigo_submercado": object})
    deficit.loc[deficit["codigo_submercado"] == 2, "codigo_submercado"] = unreadable
    return deficit


class TestDeficitBlockCodes:
    def test_the_codes_follow_the_row_order(self) -> None:
        from novomodelo_bridge.newave.id_map import deficit_block_codes

        deficit = _make_deficit_df(n_patamares=2).iloc[::-1]

        assert deficit_block_codes(deficit) == [99, 99, 2, 2, 1, 1]

    @pytest.mark.parametrize("unreadable", [None, math.nan], ids=["none", "nan"])
    def test_a_row_without_a_readable_code_is_refused(
        self, unreadable: float | None
    ) -> None:
        from novomodelo_bridge.newave.id_map import deficit_block_codes

        with pytest.raises(FieldParseError) as refused:
            deficit_block_codes(_deficit_with_unreadable_code(unreadable))

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "NUM"
        assert "submarket named 'S' no readable code" in str(refused.value)

    def test_a_submarket_declared_twice_is_refused(self) -> None:
        from novomodelo_bridge.newave.id_map import deficit_block_codes

        deficit = _make_deficit_df(n_patamares=2)
        twice = pd.concat(
            [deficit, deficit[deficit["codigo_submercado"] == 2]], ignore_index=True
        )

        with pytest.raises(
            FieldParseError, match=r"submarket codes \[2\] more than once"
        ) as refused:
            deficit_block_codes(twice)

        assert refused.value.path == "sistema.dat"
        assert refused.value.field == "NUM"

    def test_the_id_map_refuses_a_row_without_a_readable_code(self) -> None:
        with pytest.raises(FieldParseError, match="submarket named 'S' no readable"):
            _build_from_frames(
                _make_confhd_df(),
                pd.DataFrame(),
                deficit_df=_deficit_with_unreadable_code(None),
            )
