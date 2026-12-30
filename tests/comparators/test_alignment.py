"""Branch coverage for ``comparators.newave.alignment``.

``read_reference_names`` and ``build_entity_alignment`` are exercised
directly against a synthetic ``NewaveCase`` (built via the conftest
``make_case`` helper, no file I/O) and a hand-built ``NewaveIdMap`` /
``lines_json`` list -- no new fixture files are needed for this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from novomodelo_bridge.comparators.newave.alignment import (
    build_entity_alignment,
    read_reference_names,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case


def _confhd_usinas() -> pd.DataFrame:
    return pd.DataFrame(
        {"codigo_usina": [10, 20], "nome_usina": ["HYDRO A", "HYDRO B "]}
    )


def _conft_usinas() -> pd.DataFrame:
    return pd.DataFrame({"codigo_usina": [100], "nome_usina": ["THERM A"]})


def _custo_deficit(rows: list[tuple[int | None, str]]) -> pd.DataFrame:
    """One row per ``(code, name)``; a pair given again is its next deficit level."""
    return pd.DataFrame(
        [
            {
                "codigo_submercado": c,
                "nome_submercado": n,
                "patamar_deficit": rows[: index + 1].count((c, n)),
            }
            for index, (c, n) in enumerate(rows)
        ]
    )


class _FakeConfhd:
    def __init__(self, usinas: pd.DataFrame) -> None:
        self.usinas = usinas


class _FakeConft:
    def __init__(self, usinas: pd.DataFrame) -> None:
        self.usinas = usinas


class _FakeSistema:
    def __init__(self, custo_deficit: pd.DataFrame | None) -> None:
        self.custo_deficit = custo_deficit


class _KeyErrorIdMap(NewaveIdMap):
    """``NewaveIdMap`` whose enumeration and lookup disagree, to hit
    ``build_entity_alignment``'s defensive KeyError-skip.

    The real ``all_hydro_codes``/``all_thermal_codes`` are drawn from the exact
    dict ``hydro_id``/``thermal_id`` look up, so that lookup can never raise for
    a code the real class itself enumerated; overriding the lookups exercises
    the skip branch directly.
    """

    def __init__(self) -> None:
        super().__init__(
            subsystem_ids=[], hydro_codes=[10, 999], thermal_codes=[100, 888]
        )

    def hydro_id(self, newave_hydro_code: int) -> int:
        if newave_hydro_code == 999:
            raise KeyError(newave_hydro_code)
        return 0

    def thermal_id(self, newave_thermal_code: int) -> int:
        if newave_thermal_code == 888:
            raise KeyError(newave_thermal_code)
        return 0

    def bus_id(self, newave_subsystem_id: int) -> int:
        raise KeyError(newave_subsystem_id)


class TestReadReferenceNames:
    def test_reads_hydro_thermal_and_deduped_subsystem_names(
        self, tmp_path: Path
    ) -> None:
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(_conft_usinas()),
            sistema=_FakeSistema(
                _custo_deficit([(1, "SUDESTE"), (1, "SUDESTE"), (2, "SUL")])
            ),
        )
        hydro_names, thermal_names, subsystem_names = read_reference_names(case)
        assert hydro_names == {10: "HYDRO A", 20: "HYDRO B"}
        assert thermal_names == {100: "THERM A"}
        # Two custo_deficit rows for submercado 1 (one per patamar) dedupe to
        # one subsystem-name entry.
        assert subsystem_names == {1: "SUDESTE", 2: "SUL"}

    def test_custo_deficit_none_yields_empty_subsystem_names(
        self, tmp_path: Path
    ) -> None:
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(_conft_usinas()),
            sistema=_FakeSistema(None),
        )
        _, _, subsystem_names = read_reference_names(case)
        assert subsystem_names == {}

    def test_a_submarket_without_a_readable_code_is_refused(
        self, tmp_path: Path
    ) -> None:
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(_conft_usinas()),
            sistema=_FakeSistema(_custo_deficit([(1, "SUDESTE"), (None, "SUL")])),
        )

        with pytest.raises(FieldParseError) as err:
            read_reference_names(case)

        assert err.value.field == "NUM"
        assert err.value.path == "sistema.dat"


class TestBuildEntityAlignment:
    def test_aligns_hydros_thermals_and_lines(self, tmp_path: Path) -> None:
        id_map = NewaveIdMap(
            subsystem_ids=[1, 2], hydro_codes=[10, 20], thermal_codes=[100]
        )
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(_conft_usinas()),
            sistema=_FakeSistema(_custo_deficit([(1, "SUDESTE"), (2, "SUL")])),
        )
        lines_json = [{"id": 0, "source_bus_id": 1, "target_bus_id": 2, "name": "L1"}]

        alignment = build_entity_alignment(id_map, case, lines_json)

        assert {
            (h.reference_code, h.novomodelo_id, h.name) for h in alignment.hydros
        } == {
            (10, 10, "HYDRO A"),
            (20, 20, "HYDRO B"),
        }
        assert {
            (t.reference_code, t.novomodelo_id, t.name) for t in alignment.thermals
        } == {(100, 100, "THERM A")}
        assert len(alignment.lines) == 1
        line = alignment.lines[0]
        assert line.novomodelo_line_id == 0
        assert line.newave_de == 1
        assert line.newave_para == 2

    def test_unnamed_entity_falls_back_to_code_label(self, tmp_path: Path) -> None:
        """A hydro/thermal code absent from the source model names dict still
        gets an alignment entry, labelled ``code_<n>`` rather than skipped."""
        id_map = NewaveIdMap(subsystem_ids=[1], hydro_codes=[30], thermal_codes=[200])
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(pd.DataFrame({"codigo_usina": [], "nome_usina": []})),
            conft=_FakeConft(pd.DataFrame({"codigo_usina": [], "nome_usina": []})),
            sistema=_FakeSistema(None),
        )

        alignment = build_entity_alignment(id_map, case, lines_json=[])

        assert alignment.hydros[0].name == "code_30"
        assert alignment.thermals[0].name == "code_200"

    def test_line_with_unmapped_bus_is_skipped_and_reported(
        self, tmp_path: Path
    ) -> None:
        id_map = NewaveIdMap(subsystem_ids=[1, 2], hydro_codes=[10], thermal_codes=[])
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(pd.DataFrame({"codigo_usina": [], "nome_usina": []})),
            sistema=_FakeSistema(None),
        )
        lines_json = [
            {"id": 0, "source_bus_id": 1, "target_bus_id": 2, "name": "MAPPED"},
            # bus 99 is not registered in id_map -> unmapped, skipped.
            {"id": 1, "source_bus_id": 1, "target_bus_id": 99, "name": "UNMAPPED"},
        ]

        with dx.collect() as collected:
            alignment = build_entity_alignment(id_map, case, lines_json)

        assert [line.name for line in alignment.lines] == ["MAPPED"]
        [diag] = collected
        assert diag.code == "line-bus-unmapped"
        assert diag.severity is dx.Severity.WARNING
        assert diag.title == "Lines to buses with no NEWAVE submarket (1)"
        assert diag.table is not None
        assert diag.table.rows == [[1, "UNMAPPED", 1, 99]]

    def test_hydro_and_thermal_keyerror_skip_branches(self, tmp_path: Path) -> None:
        id_map = _KeyErrorIdMap()
        case = make_case(
            tmp_path,
            confhd=_FakeConfhd(_confhd_usinas()),
            conft=_FakeConft(_conft_usinas()),
            sistema=_FakeSistema(None),
        )

        alignment = build_entity_alignment(id_map, case, lines_json=[])

        assert [h.reference_code for h in alignment.hydros] == [10]
        assert [t.reference_code for t in alignment.thermals] == [100]
