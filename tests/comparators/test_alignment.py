"""Branch coverage for ``comparators.newave.alignment``.

``read_reference_names`` is exercised against a synthetic ``NewaveCase`` (built
via the conftest ``make_case`` helper, no file I/O); ``align_case_entities`` and
``plants_left_out`` against the mini deck.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from novomodelo_bridge.comparators.alignment_findings import TWIN_WARNING_REASON
from novomodelo_bridge.comparators.code_alignment import SystemAlignment
from novomodelo_bridge.comparators.newave.alignment import (
    align_case_entities,
    deck_entity_names,
    plants_left_out,
    read_reference_names,
)
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.newave.case import NewaveCase
from tests._asymmetric_case import (
    FAMILIES,
    AsymmetricScenario,
    asymmetric_scenario,
    solved_case_spec,
)
from tests.conftest import NEWAVE_MINI_DECK, make_case
from tests.novomodelo_output_builders import build_solved_case

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.code_alignment import Alignment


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


_DECK_LINES = (("3_4", 3, 4), ("4_11", 4, 11))


@pytest.fixture(scope="module")
def deck_case() -> NewaveCase:
    return NewaveCase.from_directory(NEWAVE_MINI_DECK)


def _built(
    case: NewaveCase,
    case_dir: Path,
    *,
    drop: tuple[str, ...] = (),
    lines: tuple[tuple[str, int, int], ...] = _DECK_LINES,
) -> tuple[AsymmetricScenario, SystemAlignment]:
    scenario = asymmetric_scenario(deck_entity_names(case))
    output = build_solved_case(case_dir, solved_case_spec(scenario.compared, lines))
    for directory in drop:
        shutil.rmtree(case_dir / directory)
    return scenario, align_case_entities(case, output)


def _families(aligned: SystemAlignment) -> dict[str, Alignment]:
    return dict(
        zip(FAMILIES, (aligned.hydros, aligned.thermals, aligned.buses), strict=True)
    )


class TestAlignCaseEntities:
    def test_each_family_pairs_by_code_and_keeps_the_rest_one_sided(
        self, deck_case: NewaveCase, tmp_path: Path
    ) -> None:
        scenario, aligned = _built(deck_case, tmp_path)

        for family, alignment in _families(aligned).items():
            assert {e.code for e in alignment.only_in_reference} == (
                scenario.only_in_reference[family]
            )
            assert {e.code for e in alignment.only_in_compared} == (
                scenario.only_in_compared[family]
            )
            assert {r.code for r in alignment.renamed} == scenario.renamed[family]

    def test_each_pair_carries_the_bus_of_its_own_side(
        self, deck_case: NewaveCase, tmp_path: Path
    ) -> None:
        scenario, aligned = _built(deck_case, tmp_path)

        hydros = {pair.code: pair for pair in aligned.hydros.pairs}
        thermals = {pair.code: pair for pair in aligned.thermals.pairs}
        first_bus, last_bus = (f(scenario.compared.buses) for f in (min, max))
        # TUCURUI is in the north submarket, ANGRA 2 in the south-east one; the
        # built case puts every hydro on its first bus and thermal on its last.
        assert (hydros[275].reference.bus, hydros[275].compared.bus) == (4, first_bus)
        assert (thermals[13].reference.bus, thermals[13].compared.bus) == (1, last_bus)

    def test_a_line_pairs_by_its_paired_buses_in_either_direction(
        self, deck_case: NewaveCase, tmp_path: Path
    ) -> None:
        # The case removes bus 1 and renumbers bus 2 to 13. The deck numbers its
        # lines (1,2) 0, (1,3) 1, (1,4) 2, (1,11) 3, (3,11) 4 and (4,11) 5.
        _, aligned = _built(
            deck_case,
            tmp_path,
            lines=(("3_11", 3, 11), ("11_4", 11, 4), ("3_13", 3, 13)),
        )

        lines = aligned.lines
        assert [
            (p.reference.code, p.compared.code, p.reversed) for p in lines.pairs
        ] == [(4, 1, False), (5, 2, True)]
        assert [line.code for line in lines.only_in_reference] == [0, 1, 2, 3]
        assert [line.name for line in lines.only_in_compared] == ["3_13"]

    def test_output_without_system_takes_the_ids_of_the_run(
        self, deck_case: NewaveCase, tmp_path: Path
    ) -> None:
        scenario, aligned = _built(deck_case, tmp_path, drop=("system",))

        for family, alignment in _families(aligned).items():
            compared = [p.compared for p in alignment.pairs]
            compared += alignment.only_in_compared
            assert {e.code for e in compared} == set(getattr(scenario.compared, family))
            assert {e.name for e in compared} == {""}
            assert alignment.renamed == ()

    def test_output_without_bus_generation_leaves_hydro_buses_unknown(
        self, deck_case: NewaveCase, tmp_path: Path
    ) -> None:
        _, aligned = _built(
            deck_case,
            tmp_path,
            drop=("system", "output/simulation/hydro_bus_generation"),
        )

        hydros = [p.compared for p in aligned.hydros.pairs]
        assert hydros
        assert {e.bus for e in (*hydros, *aligned.hydros.only_in_compared)} == {None}


class TestPlantsLeftOut:
    def test_the_mini_deck_leaves_out_its_fictitious_plants(
        self, deck_case: NewaveCase
    ) -> None:
        plants = plants_left_out(deck_case)

        assert [p.code for p in plants] == [
            291, 292, 294, 295, 298, 302, 303, 306, 308, 319,
        ]  # fmt: skip
        assert {p.entity_type for p in plants} == {"hydro"}
        assert {p.reason for p in plants} == {
            "fictitious plant: it generates nothing and shares a real plant's posto"
        }
        assert dict((p.code, p.name) for p in plants)[319] == "FICT.MAUA"

    def test_a_displaced_twin_points_at_the_twin_warning(
        self, deck_case: NewaveCase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            NewaveCase, "displaced_fictitious", property(lambda _self: {319: 260})
        )

        reasons = {p.code: p.reason for p in plants_left_out(deck_case)}

        assert reasons[319] == reasons[260] == TWIN_WARNING_REASON
        assert len(reasons) == 11
        assert reasons[308] != TWIN_WARNING_REASON
