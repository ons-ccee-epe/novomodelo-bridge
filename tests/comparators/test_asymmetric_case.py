"""The two-sided scenario the comparisons of unequal entity sets are tested on."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from novomodelo_bridge.comparators.code_alignment import CodedEntity, align_by_code
from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.novomodelo.readers import read_novomodelo_case_names
from tests._asymmetric_case import (
    FAMILIES,
    asymmetric_scenario,
    solved_case_spec,
)
from tests.novomodelo_output_builders import build_solved_case

if TYPE_CHECKING:
    from pathlib import Path


def _reference() -> EntityNames:
    return EntityNames(
        hydros={6: "FURNAS", 66: "ITAIPU", 275: "TUCURUI", 300: "X"},
        thermals={1: "ANGRA 1", 86: "ST.CRUZ", 90: "UTE"},
        buses={1: "SUDESTE", 2: "SUL", 3: "NORDESTE"},
    )


def test_each_family_loses_renumbers_renames_and_gains_an_entity() -> None:
    scenario = asymmetric_scenario(_reference())

    assert scenario.only_in_reference["hydros"] == {6, 66}
    assert scenario.only_in_compared["hydros"] == {301, 302}
    assert scenario.renamed["hydros"] == {275}
    assert scenario.compared.hydros[302] == "ITAIPU"
    assert scenario.compared.hydros[275] == "TUCURUI RENAMED"
    assert scenario.compared.hydros[301] == "EXTRA hydros 301"
    assert scenario.compared.hydros[300] == "X"


def test_alignment_by_code_finds_the_scenario_sets() -> None:
    scenario = asymmetric_scenario(_reference())

    for family in FAMILIES:
        reference, compared = (
            [CodedEntity(code, name) for code, name in getattr(side, family).items()]
            for side in (scenario.reference, scenario.compared)
        )
        alignment = align_by_code(family, reference, compared)

        assert {e.code for e in alignment.only_in_reference} == (
            scenario.only_in_reference[family]
        )
        assert {e.code for e in alignment.only_in_compared} == (
            scenario.only_in_compared[family]
        )
        assert {r.code for r in alignment.renamed} == scenario.renamed[family]


def test_a_family_of_two_entities_is_refused() -> None:
    reference = EntityNames(
        hydros={6: "FURNAS", 66: "ITAIPU"},
        thermals=_reference().thermals,
        buses=_reference().buses,
    )

    with pytest.raises(ValueError, match="hydros needs at least 3 entities, got 2"):
        asymmetric_scenario(reference)


def test_a_code_that_would_reach_the_auxiliary_range_is_refused() -> None:
    reference = EntityNames(
        hydros={6: "FURNAS", 66: "ITAIPU", 998: "TUCURUI"},
        thermals=_reference().thermals,
        buses=_reference().buses,
    )

    with pytest.raises(ValueError, match="coupling auxiliary plant"):
        asymmetric_scenario(reference)


def test_the_scenario_is_repeatable_and_leaves_the_reference_alone() -> None:
    reference = _reference()

    assert asymmetric_scenario(reference) == asymmetric_scenario(reference)
    assert reference == _reference()


def test_the_built_case_holds_the_compared_side(tmp_path: Path) -> None:
    scenario = asymmetric_scenario(_reference())
    lines = (("from removed", 1, 4), ("kept", 3, 4))

    output = build_solved_case(tmp_path, solved_case_spec(scenario.compared, lines))

    assert read_novomodelo_case_names(output) == scenario.compared
    written = json.loads((tmp_path / "system" / "lines.json").read_text("utf-8"))
    assert [line["name"] for line in written["lines"]] == ["kept"]
