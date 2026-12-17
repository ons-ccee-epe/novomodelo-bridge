"""Tests for the refusal of a deck that declares one entity code twice."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.errors import (
    FieldParseError,
    diagnostic_from_exception,
)
from novomodelo_bridge.core.repeated_codes import (
    refuse_repeated_codes,
    refuse_repeated_stage_records,
)


def test_codes_declared_once_each_are_accepted_in_any_order() -> None:
    refuse_repeated_codes(
        [30, 7, 12], path="confhd.dat", field="NUM", entity="hydro plant"
    )


def test_a_repeated_code_is_refused_naming_the_file_the_field_and_the_codes() -> None:
    with pytest.raises(FieldParseError) as raised:
        refuse_repeated_codes(
            [30, 7, 12, 7, 30, 7], path="confhd.dat", field="NUM", entity="hydro plant"
        )

    message = str(raised.value)
    assert "confhd.dat declares the hydro plant codes [7, 30] more than once" in message
    assert "in NUM" in message
    assert (raised.value.path, raised.value.field) == ("confhd.dat", "NUM")


def test_the_refusal_reports_as_a_malformed_field() -> None:
    with pytest.raises(FieldParseError) as raised:
        refuse_repeated_codes([1, 1], path="conft.dat", field="NUM", entity="thermal")

    diagnostic = diagnostic_from_exception(raised.value, context="Conversion")
    assert diagnostic.code == "source-field-parse"
    assert diagnostic.notes == ["file: conft.dat", "field: NUM"]


def test_a_plant_repeated_on_other_stages_under_one_subsystem_is_accepted() -> None:
    refuse_repeated_stage_records(
        [(15, 1, 1), (15, 1, 2), (15, 1, 4), (1, 2, 1)],
        path="dadger.rvN",
        record="CT",
        entity="thermal plant",
    )


def test_a_plant_under_two_subsystems_is_refused() -> None:
    with pytest.raises(FieldParseError) as raised:
        refuse_repeated_stage_records(
            [(15, 1, 1), (15, 2, 2), (1, 2, 1)],
            path="dadger.rvN",
            record="CT",
            entity="thermal plant",
        )

    message = str(raised.value)
    assert "the thermal plant codes [15] under more than one subsystem in CT" in message
    assert (raised.value.path, raised.value.field) == (
        "dadger.rvN",
        "CT codigo_usina",
    )


def test_a_plant_declared_twice_for_one_stage_is_refused() -> None:
    with pytest.raises(FieldParseError) as raised:
        refuse_repeated_stage_records(
            [(15, 1, 1), (15, 1, 1), (1, 2, 1)],
            path="dadgnl.rvN",
            record="TG",
            entity="thermal plant",
        )

    message = str(raised.value)
    assert "the thermal plant codes [15] more than once for one stage in TG" in message
    assert raised.value.path == "dadgnl.rvN"


def test_both_kinds_of_repeat_are_listed_in_one_refusal() -> None:
    with pytest.raises(FieldParseError) as raised:
        refuse_repeated_stage_records(
            [(15, 1, 1), (15, 2, 1), (4, 1, 3), (4, 1, 3)],
            path="dadger.rvN",
            record="CT",
            entity="thermal plant",
        )

    message = str(raised.value)
    assert "codes [15] under more than one subsystem" in message
    assert "codes [4] more than once for one stage" in message
