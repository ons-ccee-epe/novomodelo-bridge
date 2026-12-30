"""Tests for ``comparators.alignment_findings``: the diagnostics the comparisons
share for the entities aligned by code."""

from __future__ import annotations

import pytest

from novomodelo_bridge.comparators.alignment_findings import (
    TWIN_WARNING_REASON,
    NotConverted,
    one_sided_entities,
    plants_not_converted,
    renamed_entities,
)
from novomodelo_bridge.comparators.code_alignment import (
    Alignment,
    CodedEntity,
    LineAlignment,
    LineEnds,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, collect

_NEWAVE = ("NEWAVE", "novomodelo")
_VERSION = ("baseline", "candidate")


def _alignment(
    entity_type: str,
    reference: dict[int, str],
    compared: dict[int, str],
) -> Alignment:
    return align_by_code(
        entity_type,
        [CodedEntity(code, name) for code, name in reference.items()],
        [CodedEntity(code, name) for code, name in compared.items()],
    )


def _lines(reference: list[LineEnds], compared: list[LineEnds]) -> LineAlignment:
    buses = {code: f"B{code}" for code in (1, 2, 3)}
    return align_lines(reference, compared, _alignment("bus", buses, buses))


def _rows(finding: Diagnostic | None) -> list[list[object]]:
    assert finding is not None
    assert finding.table is not None
    return [list(row) for row in finding.table.rows]


class TestOneSidedEntities:
    def test_each_entity_of_one_side_is_a_row_under_the_label_of_its_side(
        self,
    ) -> None:
        hydro = _alignment("hydro", {3: "CAMARGOS"}, {7: ""})

        finding = one_sided_entities([hydro], _NEWAVE)

        assert finding is not None
        assert finding.code == "entity-one-sided"
        assert finding.severity == Severity.WARNING
        assert finding.category == "Compare data"
        assert finding.title == "Entities found on one side only (2)"
        assert finding.summary == (
            "The listed entities have a code that only one side holds, so nothing "
            "is compared with them. The report shows each of them alone, with the "
            "values of its own side, and the verdict does not cover them."
        )
        assert finding.table is not None
        assert finding.table.columns == ["Code", "Name", "Entity type", "Side"]
        assert _rows(finding) == [
            [3, "CAMARGOS", "hydro", "NEWAVE"],
            [7, "7", "hydro", "novomodelo"],
        ]

    def test_rows_are_ordered_by_entity_type_then_code(self) -> None:
        thermal = _alignment("thermal", {1: "T1"}, {})
        hydro = _alignment("hydro", {8: "H8"}, {2: "H2"})

        finding = one_sided_entities([thermal, hydro], _NEWAVE)

        assert _rows(finding) == [
            [2, "H2", "hydro", "novomodelo"],
            [8, "H8", "hydro", "NEWAVE"],
            [1, "T1", "thermal", "NEWAVE"],
        ]

    def test_a_one_sided_line_is_listed_among_the_entities(self) -> None:
        hydro = _alignment("hydro", {5: "H5"}, {})
        bus = _alignment("bus", {4: "NE"}, {})
        lines = _lines([LineEnds(11, "SE-S", 1, 2)], [])

        finding = one_sided_entities([hydro, bus], _NEWAVE, lines)

        assert finding is not None
        assert finding.title == "Entities found on one side only (3)"
        assert _rows(finding) == [
            [4, "NE", "bus", "NEWAVE"],
            [5, "H5", "hydro", "NEWAVE"],
            [11, "SE-S", "line", "NEWAVE"],
        ]

    def test_one_line_code_on_both_sides_between_other_buses_is_two_rows(
        self,
    ) -> None:
        lines = _lines([LineEnds(10, "SE-S", 1, 2)], [LineEnds(10, " ", 1, 3)])

        finding = one_sided_entities([], _NEWAVE, lines)

        assert _rows(finding) == [
            [10, "SE-S", "line", "NEWAVE"],
            [10, "10", "line", "novomodelo"],
        ]

    def test_no_alignment_gives_no_finding(self) -> None:
        assert one_sided_entities([], _NEWAVE) is None

    def test_only_pairs_give_no_finding(self) -> None:
        hydro = _alignment("hydro", {1: "A"}, {1: "A"})

        assert one_sided_entities([hydro], _NEWAVE, lines=None) is None
        assert (
            one_sided_entities(
                [hydro],
                _NEWAVE,
                _lines([LineEnds(10, "", 1, 2)], [LineEnds(20, "", 2, 1)]),
            )
            is None
        )


class TestRenamedEntities:
    def test_a_pair_named_differently_is_a_row_under_the_reference_name(self) -> None:
        hydro = _alignment("hydro", {6: " FURNAS "}, {6: " FURNAS NOVA "})

        finding = renamed_entities([hydro], _NEWAVE)

        assert finding is not None
        assert finding.code == "entity-renamed"
        assert finding.severity == Severity.INFO
        assert finding.category == "Compare data"
        assert finding.title == "Entities named differently on the two sides (1)"
        assert finding.summary == (
            "The listed entities have the same code on both sides and are compared "
            "as one, under the name NEWAVE gives them."
        )
        assert finding.table is not None
        assert finding.table.columns == [
            "Code",
            "Name",
            "Entity type",
            "Name in novomodelo",
        ]
        assert _rows(finding) == [[6, "FURNAS", "hydro", "FURNAS NOVA"]]

    @pytest.mark.parametrize(
        ("reference_name", "compared_name"),
        [(" Furnas ", "FURNAS"), ("FURNAS", ""), ("", "FURNAS")],
    )
    def test_case_blanks_and_a_missing_name_are_not_a_renaming(
        self, reference_name: str, compared_name: str
    ) -> None:
        hydro = _alignment("hydro", {6: reference_name}, {6: compared_name})

        assert renamed_entities([hydro], _NEWAVE) is None

    def test_no_alignment_gives_no_finding(self) -> None:
        assert renamed_entities([], _NEWAVE) is None

    def test_rows_are_ordered_by_entity_type_then_code(self) -> None:
        hydro = _alignment("hydro", {1: "A"}, {1: "Z"})
        bus = _alignment("bus", {9: "SE"}, {9: "SUDESTE"})

        finding = renamed_entities([hydro, bus], _NEWAVE)

        assert finding is not None
        assert finding.title == "Entities named differently on the two sides (2)"
        assert _rows(finding) == [
            [9, "SE", "bus", "SUDESTE"],
            [1, "A", "hydro", "Z"],
        ]

    def test_the_side_labels_name_the_column_and_the_summary(self) -> None:
        hydro = _alignment("hydro", {6: "FURNAS"}, {6: "FURNAS NOVA"})

        finding = renamed_entities([hydro], _VERSION)

        assert finding is not None
        assert finding.table is not None
        assert finding.table.columns[-1] == "Name in candidate"
        assert finding.summary.endswith("under the name baseline gives them.")


class TestPlantsNotConverted:
    def test_each_plant_is_a_row_with_its_reason(self) -> None:
        rows = [NotConverted("hydro", 300, " FICT.SERRA M ", "fictitious plant")]

        finding = plants_not_converted(rows, "NEWAVE")

        assert finding is not None
        assert finding.code == "plants-not-converted"
        assert finding.severity == Severity.INFO
        assert finding.category == "Compare data"
        assert (
            finding.title == "NEWAVE plants the conversion leaves out of the case (1)"
        )
        assert finding.summary == (
            "The conversion does not carry the listed plants of the NEWAVE deck to "
            "the case, for the reason given. The comparison has no case plant to "
            "compare them with, so they are not listed among the entities found on "
            "one side only."
        )
        assert finding.table is not None
        assert finding.table.columns == ["Code", "Name", "Entity type", "Reason"]
        assert _rows(finding) == [[300, "FICT.SERRA M", "hydro", "fictitious plant"]]

    def test_no_plant_gives_no_finding(self) -> None:
        assert plants_not_converted([], "NEWAVE") is None

    def test_rows_are_ordered_by_entity_type_then_code(self) -> None:
        rows = [
            NotConverted("thermal", 5, "T5", "r"),
            NotConverted("hydro", 9, "H9", "r"),
            NotConverted("hydro", 2, "H2", "r"),
        ]

        finding = plants_not_converted(rows, "NEWAVE")

        assert [(row[2], row[0]) for row in _rows(finding)] == [
            ("hydro", 2),
            ("hydro", 9),
            ("thermal", 5),
        ]

    def test_the_source_model_names_the_title_and_the_summary(self) -> None:
        finding = plants_not_converted([NotConverted("hydro", 1, "A", "r")], "DECOMP")

        assert finding is not None
        assert (
            finding.title == "DECOMP plants the conversion leaves out of the case (1)"
        )
        assert "plants of the DECOMP deck" in finding.summary

    def test_a_plant_the_twin_warning_lists_points_to_that_warning(self) -> None:
        rows = [
            NotConverted("hydro", 301, "FICT.X", TWIN_WARNING_REASON),
            NotConverted("hydro", 44, "REAL X", TWIN_WARNING_REASON),
        ]

        finding = plants_not_converted(rows, "NEWAVE")

        assert TWIN_WARNING_REASON == (
            "left out with its fictitious twin; see the warning on future plants "
            "left out with their fictitious twins"
        )
        assert _rows(finding) == [
            [44, "REAL X", "hydro", TWIN_WARNING_REASON],
            [301, "FICT.X", "hydro", TWIN_WARNING_REASON],
        ]


def test_the_builders_hand_their_findings_back_without_emitting_them() -> None:
    hydro = _alignment("hydro", {1: "A", 2: "B"}, {1: "Z"})

    with collect() as emitted:
        findings = [
            one_sided_entities([hydro], _NEWAVE),
            renamed_entities([hydro], _NEWAVE),
            plants_not_converted([NotConverted("hydro", 3, "C", "r")], "NEWAVE"),
        ]

    assert None not in findings
    assert emitted == []
