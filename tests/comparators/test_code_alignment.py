"""Tests for ``comparators.code_alignment``: entities paired by code, and lines
paired by the buses at their ends."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    CodePair,
    LineAlignment,
    LineEnds,
    OneSided,
    Renamed,
    align_by_code,
    align_lines,
    line_flows,
)


def _entities(*entries: tuple[int, str]) -> list[CodedEntity]:
    return [CodedEntity(code, name) for code, name in entries]


def _buses(reference: Iterable[int], compared: Iterable[int]) -> Alignment:
    return align_by_code(
        "bus",
        [CodedEntity(code, f"B{code}") for code in reference],
        [CodedEntity(code, f"B{code}") for code in compared],
    )


def _line(code: int, source: int, target: int, name: str = "") -> LineEnds:
    return LineEnds(code, name, source, target)


def _codes(lines: Iterable[LineEnds]) -> list[int]:
    return [line.code for line in lines]


def _pair_codes(alignment: LineAlignment) -> list[tuple[int, int]]:
    return [(pair.reference.code, pair.compared.code) for pair in alignment.pairs]


class TestPairsByCode:
    def test_a_code_on_both_sides_pairs_and_the_others_stay_on_their_side(
        self,
    ) -> None:
        alignment = align_by_code(
            "hydro",
            _entities((1, "A"), (3, "C"), (5, "E")),
            _entities((1, "A2"), (5, "E"), (7, "G")),
        )

        assert alignment.entity_type == "hydro"
        assert [pair.code for pair in alignment.pairs] == [1, 5]
        assert [entity.code for entity in alignment.only_in_reference] == [3]
        assert [entity.code for entity in alignment.only_in_compared] == [7]
        assert alignment.renamed == (Renamed(1, "A", "A2"),)

    def test_a_pair_holds_each_sides_own_entity(self) -> None:
        reference = CodedEntity(2, "A", bus=1)
        compared = CodedEntity(2, "A", bus=4)

        alignment = align_by_code("thermal", [reference], [compared])

        assert alignment.pairs == (CodePair(2, reference, compared),)

    def test_two_empty_sides_give_an_empty_alignment(self) -> None:
        alignment = align_by_code("hydro", [], [])

        assert alignment == Alignment("hydro", (), (), ())
        assert alignment.one_sided == ()
        assert alignment.renamed == ()

    @pytest.mark.parametrize("side", [REFERENCE, COMPARED])
    def test_an_empty_side_leaves_every_entity_on_the_other(self, side: str) -> None:
        entities = _entities((2, "B"), (1, "A"))
        reference, compared = (entities, []) if side == "reference" else ([], entities)

        alignment = align_by_code("hydro", reference, compared)

        assert alignment.pairs == ()
        assert [(item.entity.code, item.side) for item in alignment.one_sided] == [
            (1, side),
            (2, side),
        ]

    def test_one_sided_lists_the_reference_before_the_compared_side_by_code(
        self,
    ) -> None:
        alignment = align_by_code(
            "thermal",
            _entities((8, "H"), (2, "B")),
            _entities((9, "I"), (1, "A")),
        )

        assert [(item.side, item.entity.code) for item in alignment.one_sided] == [
            ("reference", 2),
            ("reference", 8),
            ("compared", 1),
            ("compared", 9),
        ]


class TestNameNeverPairs:
    def test_one_name_under_two_codes_is_two_one_sided_entities(self) -> None:
        alignment = align_by_code(
            "hydro", _entities((4, "FURNAS")), _entities((9, "FURNAS"))
        )

        assert alignment.pairs == ()
        assert alignment.one_sided == (
            OneSided(CodedEntity(4, "FURNAS"), "reference"),
            OneSided(CodedEntity(9, "FURNAS"), "compared"),
        )

    def test_one_code_under_two_names_is_a_pair(self) -> None:
        alignment = align_by_code(
            "hydro", _entities((4, "FURNAS")), _entities((4, "MARIMBONDO"))
        )

        assert [pair.code for pair in alignment.pairs] == [4]
        assert alignment.one_sided == ()


class TestRenamed:
    def test_only_names_that_differ_beyond_blanks_and_case_are_listed(self) -> None:
        alignment = align_by_code(
            "hydro",
            _entities((2, "A"), (1, " Furnas ")),
            _entities((1, "FURNAS"), (2, "B")),
        )

        assert alignment.renamed == (Renamed(2, "A", "B"),)

    @pytest.mark.parametrize(
        ("reference_name", "compared_name"),
        [("", "A"), ("A", ""), ("  ", "A"), ("", "")],
    )
    def test_a_missing_name_on_either_side_is_not_a_renaming(
        self, reference_name: str, compared_name: str
    ) -> None:
        alignment = align_by_code(
            "hydro",
            _entities((1, reference_name)),
            _entities((1, compared_name)),
        )

        assert alignment.renamed == ()

    def test_renamed_pairs_are_listed_by_code(self) -> None:
        alignment = align_by_code(
            "bus",
            _entities((3, "C"), (1, "A")),
            _entities((3, "Z"), (1, "Y")),
        )

        assert [renamed.code for renamed in alignment.renamed] == [1, 3]


class TestLabel:
    @pytest.mark.parametrize(
        ("reference_name", "compared_name", "label"),
        [
            (" Furnas ", "OTHER", "Furnas"),
            ("  ", " Compared ", "Compared"),
            ("  ", "", "4"),
            ("", "", "4"),
        ],
    )
    def test_a_pair_is_labelled_by_the_first_name_it_has_else_its_code(
        self, reference_name: str, compared_name: str, label: str
    ) -> None:
        (pair,) = align_by_code(
            "hydro",
            _entities((4, reference_name)),
            _entities((4, compared_name)),
        ).pairs

        assert pair.label == label

    @pytest.mark.parametrize(("name", "label"), [(" Furnas ", "Furnas"), (" ", "7")])
    def test_a_one_sided_entity_is_labelled_by_its_name_else_its_code(
        self, name: str, label: str
    ) -> None:
        assert OneSided(CodedEntity(7, name), REFERENCE).label == label


class TestRepeatedCode:
    @pytest.mark.parametrize("side", [REFERENCE, COMPARED])
    def test_a_side_that_repeats_a_code_is_refused(self, side: str) -> None:
        repeated = _entities((2, "A"), (2, "B"))
        reference, compared = (repeated, []) if side == "reference" else ([], repeated)

        with pytest.raises(
            ValueError, match=f"^hydro code 2 appears twice on the {side} side$"
        ):
            align_by_code("hydro", reference, compared)


class TestOrderIndependence:
    def test_the_same_entities_in_another_order_give_an_equal_alignment(self) -> None:
        reference = _entities((5, "E"), (1, "A"), (3, "C"), (8, "H"))
        compared = _entities((7, "G"), (5, "E"), (1, "A2"), (2, "B"))

        assert align_by_code("hydro", reference, compared) == align_by_code(
            "hydro", reversed(reference), reversed(compared)
        )


class TestAlignLines:
    def test_lines_pair_by_their_buses_and_swapped_ends_are_reversed(self) -> None:
        buses = _buses([1, 2, 3], [1, 2, 3])

        alignment = align_lines(
            [_line(10, 1, 2), _line(11, 2, 3)],
            [_line(20, 2, 1), _line(21, 1, 3)],
            buses,
        )

        assert _pair_codes(alignment) == [(10, 20)]
        assert alignment.pairs[0].reversed is True
        assert _codes(alignment.only_in_reference) == [11]
        assert _codes(alignment.only_in_compared) == [21]

    def test_lines_in_the_same_direction_are_not_reversed(self) -> None:
        (pair,) = align_lines(
            [_line(10, 2, 1)], [_line(20, 2, 1)], _buses([1, 2], [1, 2])
        ).pairs

        assert pair.reversed is False

    def test_a_line_from_a_bus_to_itself_pairs_and_is_not_reversed(self) -> None:
        (pair,) = align_lines(
            [_line(10, 1, 1)], [_line(20, 1, 1)], _buses([1], [1])
        ).pairs

        assert (pair.reference.code, pair.compared.code) == (10, 20)
        assert pair.reversed is False

    @pytest.mark.parametrize("compared_far_bus", [4, 3])
    def test_a_line_on_a_bus_only_one_side_holds_pairs_with_nothing(
        self, compared_far_bus: int
    ) -> None:
        buses = align_by_code(
            "bus",
            _entities((1, "SE"), (2, "S"), (3, "NE")),
            _entities((1, "SE"), (2, "S"), (4, "NE")),
        )

        alignment = align_lines(
            [_line(11, 2, 3)], [_line(21, 2, compared_far_bus)], buses
        )

        assert alignment.pairs == ()
        assert _codes(alignment.only_in_reference) == [11]
        assert _codes(alignment.only_in_compared) == [21]

    def test_buses_of_one_code_under_two_names_carry_their_lines(self) -> None:
        buses = align_by_code(
            "bus",
            _entities((2, "S"), (3, "NORTE")),
            _entities((2, "S"), (3, "IMPERATRIZ")),
        )

        alignment = align_lines([_line(11, 2, 3)], [_line(21, 2, 3)], buses)

        assert _pair_codes(alignment) == [(11, 21)]

    @pytest.mark.parametrize(
        ("reference", "compared", "pairs", "only_reference", "only_compared"),
        [
            ([30, 31], [31], [(31, 31)], [30], []),
            ([31], [30, 31], [(31, 31)], [], [30]),
            ([30, 31], [31, 30], [(30, 30), (31, 31)], [], []),
            ([30, 31], [32], [], [30, 31], [32]),
        ],
    )
    def test_parallel_lines_pair_by_line_code(
        self,
        reference: list[int],
        compared: list[int],
        pairs: list[tuple[int, int]],
        only_reference: list[int],
        only_compared: list[int],
    ) -> None:
        alignment = align_lines(
            [_line(code, 1, 2) for code in reference],
            [_line(code, 1, 2) for code in compared],
            _buses([1, 2], [1, 2]),
        )

        assert _pair_codes(alignment) == pairs
        assert _codes(alignment.only_in_reference) == only_reference
        assert _codes(alignment.only_in_compared) == only_compared

    def test_a_name_and_a_line_code_do_not_pair_lines_on_other_buses(self) -> None:
        alignment = align_lines(
            [_line(10, 1, 2, "SE-S")],
            [_line(10, 1, 3, "SE-S")],
            _buses([1, 2, 3], [1, 2, 3]),
        )

        assert alignment.pairs == ()
        assert _codes(alignment.only_in_reference) == [10]
        assert _codes(alignment.only_in_compared) == [10]

    @pytest.mark.parametrize(
        ("reference_name", "compared_name", "label"),
        [(" SE-S ", "S-SE", "SE-S"), ("  ", " S-SE ", "S-SE"), ("", "", "10")],
    )
    def test_a_pair_is_labelled_by_the_first_name_it_has_else_the_reference_code(
        self, reference_name: str, compared_name: str, label: str
    ) -> None:
        (pair,) = align_lines(
            [_line(10, 1, 2, reference_name)],
            [_line(20, 1, 2, compared_name)],
            _buses([1, 2], [1, 2]),
        ).pairs

        assert pair.label == label

    def test_two_empty_sides_give_an_empty_alignment(self) -> None:
        alignment = align_lines([], [], _buses([], []))

        assert alignment == LineAlignment((), (), ())
        assert alignment.one_sided == ()

    def test_every_line_is_one_sided_when_no_bus_pairs(self) -> None:
        reference, compared = _line(10, 1, 2), _line(20, 1, 2)

        alignment = align_lines([reference], [compared], _buses([1, 2], [3, 4]))

        assert alignment.pairs == ()
        assert alignment.one_sided == ((reference, "reference"), (compared, "compared"))

    def test_lines_are_listed_by_their_buses_then_code_in_any_input_order(
        self,
    ) -> None:
        buses = _buses([1, 2, 3, 4], [1, 2, 3, 5])
        reference = [
            _line(7, 3, 2),
            _line(9, 2, 1),
            _line(2, 2, 4),
            _line(8, 1, 2),
            _line(5, 1, 3),
            _line(3, 4, 1),
        ]
        compared = [
            _line(30, 3, 5),
            _line(6, 2, 3),
            _line(9, 1, 2),
            _line(31, 5, 1),
            _line(8, 1, 2),
        ]

        alignment = align_lines(reference, compared, buses)

        assert alignment == align_lines(reversed(reference), reversed(compared), buses)
        assert _pair_codes(alignment) == [(8, 8), (9, 9), (7, 6)]
        assert [pair.reversed for pair in alignment.pairs] == [False, True, True]
        assert _codes(alignment.only_in_reference) == [5, 3, 2]
        assert _codes(alignment.only_in_compared) == [31, 30]

    @pytest.mark.parametrize("side", [REFERENCE, COMPARED])
    def test_a_side_that_repeats_a_line_code_is_refused(self, side: str) -> None:
        repeated = [_line(7, 1, 2), _line(7, 2, 3)]
        reference, compared = (repeated, []) if side == "reference" else ([], repeated)

        with pytest.raises(
            ValueError, match=f"^line code 7 appears twice on the {side} side$"
        ):
            align_lines(reference, compared, _buses([], []))


class TestLineFlows:
    """Directed flows between two buses oriented onto the lines that join them."""

    def test_a_row_in_the_lines_direction_keeps_its_sign(self) -> None:
        assert line_flows([(1, 2, 0, 250.0)], [_line(7, 1, 2)]) == {(7, 0): 250.0}

    def test_a_row_against_the_lines_direction_is_negated(self) -> None:
        assert line_flows([(1, 2, 0, 250.0)], [_line(7, 2, 1)]) == {(7, 0): -250.0}

    def test_the_two_directions_of_one_line_net_to_one_value(self) -> None:
        flows = [(1, 2, 0, 250.0), (2, 1, 0, 90.0), (1, 2, 1, 5.0)]

        assert line_flows(flows, [_line(0, 1, 2)]) == {(0, 0): 160.0, (0, 1): 5.0}

    def test_a_line_declared_in_the_rows_direction_wins(self) -> None:
        lines = [_line(0, 2, 1), _line(1, 1, 2)]

        assert line_flows([(1, 2, 0, 10.0)], lines) == {(1, 0): 10.0}
        assert line_flows([(2, 1, 0, 10.0)], lines) == {(0, 0): 10.0}

    def test_a_row_between_buses_no_line_joins_is_left_out(self) -> None:
        # No route is built out of two lines: 1-3 through 2 stays unjoined.
        lines = [_line(0, 1, 2), _line(1, 2, 3)]

        assert line_flows([(1, 3, 0, 10.0)], lines) == {}
