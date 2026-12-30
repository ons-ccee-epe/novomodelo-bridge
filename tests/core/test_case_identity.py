"""Tests for :mod:`novomodelo_bridge.core.case_identity`: a deck and a case are
paired by name, so a case numbered by deck code and one numbered by position
both read; a case of another deck is refused, and so is a run output holding
hydro ids its case does not hold. The rule that refuses a case numbered by
position takes the version that converted it, else a hydro id 0."""

from __future__ import annotations

import re

import pytest

from novomodelo_bridge.core.case_identity import (
    CaseIds,
    EntityNames,
    match_output_hydros,
    name_key,
    pair_by_name,
    refuse_positional_case,
)
from novomodelo_bridge.core.errors import (
    CaseIdentityError,
    CaseNumberedByPositionError,
    RepeatedEntityNameError,
    diagnostic_from_exception,
)

_DECK = EntityNames(
    hydros={1: "CAMARGOS", 2: "ITUTINGA", 6: "FURNAS", 275: "TUCURUI"},
    thermals={13: "ANGRA 1", 86: "SANTA CRUZ", 224: "LINHARES"},
    buses={1: "SE", 2: "S", 3: "NE", 4: "N", 6: "IV", 11: "FC"},
)
_CODE_CASE = _DECK
_POSITION_CASE = EntityNames(
    hydros={0: "CAMARGOS", 1: "ITUTINGA", 2: "FURNAS", 3: "TUCURUI"},
    thermals={0: "ANGRA 1", 1: "SANTA CRUZ", 2: "LINHARES"},
    buses={0: "SE", 1: "S", 2: "NE", 3: "N", 4: "FC", 5: "IV"},
)


class TestNameKey:
    def test_blanks_around_the_name_and_its_case_do_not_count(self) -> None:
        assert name_key("  Furnas ") == name_key("FURNAS") == "FURNAS"

    def test_blanks_inside_the_name_count(self) -> None:
        assert name_key("ANGRA 1") != name_key("ANGRA1")


class TestPairByName:
    def test_a_case_numbered_by_deck_code_pairs_every_entity_with_its_own_id(
        self,
    ) -> None:
        ids = pair_by_name(_DECK, _CODE_CASE)

        assert ids.hydros == {1: 1, 2: 2, 6: 6, 275: 275}
        assert ids.thermals == {13: 13, 86: 86, 224: 224}
        assert ids.buses == {1: 1, 2: 2, 3: 3, 4: 4, 6: 6, 11: 11}

    def test_a_case_numbered_by_position_pairs_each_code_with_its_position(
        self,
    ) -> None:
        ids = pair_by_name(_DECK, _POSITION_CASE)

        assert ids.hydros == {1: 0, 2: 1, 6: 2, 275: 3}
        assert ids.thermals == {13: 0, 86: 1, 224: 2}
        assert ids.buses == {1: 0, 2: 1, 3: 2, 4: 3, 6: 5, 11: 4}

    def test_names_pair_without_the_blanks_around_them_and_in_any_case(
        self,
    ) -> None:
        case = EntityNames(
            hydros={0: " camargos", 1: "Itutinga ", 2: "furnas", 3: "Tucurui"}
        )

        ids = pair_by_name(EntityNames(hydros=_DECK.hydros), case)

        assert ids.hydros == {1: 0, 2: 1, 6: 2, 275: 3}

    def test_a_case_without_hydros_keeps_every_deck_id(self) -> None:
        ids = pair_by_name(_DECK, EntityNames())

        assert ids == CaseIds()
        assert ids.hydro(275) == 275
        assert ids.thermal(86) == 86
        assert ids.bus(6) == 6

    def test_a_case_of_another_deck_is_refused_naming_the_plants_that_differ(
        self,
    ) -> None:
        case = EntityNames(hydros={0: "CAMARGOS", 1: "ITUTINGA", 2: "MARIMBONDO"})

        with pytest.raises(CaseIdentityError) as raised:
            pair_by_name(_DECK, case)

        message = str(raised.value)
        assert "the hydro plant names differ between the case and the deck" in message
        assert "converts 4 hydro plants and the case holds 3" in message
        assert "names only the case holds: ['MARIMBONDO']" in message
        assert "names only the deck holds: ['FURNAS', 'TUCURUI']" in message
        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation == (
            "Run the command against the deck the case was converted from."
        )

    def test_a_renamed_plant_is_refused_even_under_the_same_count(self) -> None:
        case = EntityNames(hydros={**_DECK.hydros, 6: "FURNAS II"})

        with pytest.raises(
            CaseIdentityError, match="only the case holds: \\['FURNAS II'\\]"
        ):
            pair_by_name(_DECK, case)

    def test_the_refusal_names_no_conversion_order(self) -> None:
        case = EntityNames(hydros={0: "CAMARGOS"})

        with pytest.raises(CaseIdentityError) as raised:
            pair_by_name(_DECK, case)

        message = str(raised.value)
        assert "position" not in message
        assert "convert the deck again" not in message


class TestRepeatedNames:
    @pytest.mark.parametrize(
        ("deck", "case", "repeated"),
        [
            (
                EntityNames(hydros={1: "CAMARGOS", 2: "camargos "}),
                EntityNames(hydros={0: "CAMARGOS", 1: "X"}),
                "the deck gives one name to more than one hydro plant: 'CAMARGOS'",
            ),
            (
                _DECK,
                EntityNames(
                    hydros=_POSITION_CASE.hydros,
                    thermals={0: "ANGRA 1", 1: "ANGRA 1", 2: "LINHARES"},
                ),
                "the case gives one name to more than one thermal plant: 'ANGRA 1'",
            ),
            (
                EntityNames(hydros=_DECK.hydros, buses={1: "SE", 2: "SE"}),
                _POSITION_CASE,
                "the deck gives one name to more than one bus: 'SE'",
            ),
        ],
        ids=["deck-hydros", "case-thermals", "deck-buses"],
    )
    def test_a_name_given_to_two_entities_of_one_side_is_refused(
        self, deck: EntityNames, case: EntityNames, repeated: str
    ) -> None:
        with pytest.raises(RepeatedEntityNameError) as raised:
            pair_by_name(deck, case)

        assert repeated in str(raised.value)
        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation is not None
        assert "name of its own" in diagnostic.remediation

    def test_a_repeated_case_name_the_deck_lacks_is_not_paired_and_passes(
        self,
    ) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros,
            thermals={**_POSITION_CASE.thermals, 7: "AUX", 8: "AUX"},
        )

        assert pair_by_name(_DECK, case).thermals == {13: 0, 86: 1, 224: 2}


class TestUnpairedThermalsAndBuses:
    @pytest.mark.parametrize(
        ("deck", "case", "message"),
        [
            (
                EntityNames(
                    hydros=_DECK.hydros, thermals={**_DECK.thermals, 300: "NOVA"}
                ),
                _POSITION_CASE,
                "the thermal plant names differ between the case and the deck: the "
                "deck converts 1 thermal plant the case does not hold; names only "
                "the deck holds: ['NOVA']",
            ),
            (
                _DECK,
                EntityNames(
                    hydros=_POSITION_CASE.hydros,
                    buses={i: n for i, n in _POSITION_CASE.buses.items() if n != "IV"},
                ),
                "the bus names differ between the case and the deck: the deck "
                "converts 1 bus the case does not hold; names only the deck holds: "
                "['IV']",
            ),
        ],
        ids=["thermal", "bus"],
    )
    def test_a_deck_entity_the_case_lacks_is_refused_naming_it(
        self, deck: EntityNames, case: EntityNames, message: str
    ) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            pair_by_name(deck, case)

        assert str(raised.value) == message
        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation == (
            "Run the command against the deck the case was converted from."
        )

    def test_a_deck_thermal_whose_id_the_case_gives_to_another_name_is_refused(
        self,
    ) -> None:
        deck = EntityNames(hydros=_DECK.hydros, thermals={**_DECK.thermals, 2: "NOVA"})

        with pytest.raises(
            CaseIdentityError, match="only the deck holds: \\['NOVA'\\]"
        ):
            pair_by_name(deck, _POSITION_CASE)

    def test_the_refusal_lists_the_names_in_deck_code_order(self) -> None:
        case = EntityNames(hydros=_POSITION_CASE.hydros, thermals={0: "OUTRA"})

        with pytest.raises(
            CaseIdentityError,
            match=(
                "converts 3 thermal plants the case does not hold; names only the "
                "deck holds: \\['ANGRA 1', 'SANTA CRUZ', 'LINHARES'\\]"
            ),
        ):
            pair_by_name(_DECK, case)

    def test_a_case_thermal_the_deck_lacks_is_left_alone(self) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros,
            thermals={**_POSITION_CASE.thermals, 9: "PSERGIPE I"},
        )

        assert pair_by_name(_DECK, case).thermals == {13: 0, 86: 1, 224: 2}

    def test_a_case_bus_the_deck_lacks_is_left_alone(self) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros, buses={**_POSITION_CASE.buses, 9: "EXTRA"}
        )

        assert (
            pair_by_name(_DECK, case).buses == pair_by_name(_DECK, _POSITION_CASE).buses
        )


class TestCaseIdsLookups:
    def test_the_deck_id_of_a_case_id_inverts_the_pairing(self) -> None:
        ids = pair_by_name(_DECK, _POSITION_CASE)

        assert [ids.deck_hydro(i) for i in range(4)] == [1, 2, 6, 275]
        assert [ids.deck_bus(i) for i in range(6)] == [1, 2, 3, 4, 11, 6]
        assert ids.deck_thermal(1) == 86

    def test_a_deck_id_the_pairing_moved_is_no_case_id(self) -> None:
        ids = pair_by_name(_DECK, _POSITION_CASE)

        assert ids.deck_hydro(6) is None
        assert ids.deck_bus(11) is None

    def test_a_case_id_outside_the_pairing_maps_to_itself(self) -> None:
        ids = pair_by_name(_DECK, _POSITION_CASE)

        assert ids.deck_hydro(1001) == 1001
        assert ids.deck_thermal(500) == 500

    def test_the_default_maps_every_id_to_itself_both_ways(self) -> None:
        ids = CaseIds()

        assert (ids.hydro(66), ids.deck_hydro(66)) == (66, 66)
        assert (ids.bus(6), ids.deck_bus(6)) == (6, 6)


class TestRefusePositionalCase:
    @pytest.mark.parametrize(
        ("bridge_version", "hydro_ids", "refusal"),
        [
            ("0.23.2", [6, 66], "version 0.23.2"),
            ("0.23.9", [1, 2], "version 0.23.9"),
            ("0.9.0", [1, 2], "version 0.9.0"),
            ("0.24.0", [0, 1], None),
            ("0.25.0", [0, 1], None),
            ("1.0", [0, 1], None),
            ("0.24.1.dev3+gabc", [0], None),
            (None, [0, 1], "hydro plant with id 0"),
            (None, [1, 2], None),
            (None, [], None),
            ("dev", [1, 2], None),
            ("dev", [0], "hydro plant with id 0"),
        ],
    )
    def test_the_version_decides_and_id_0_only_without_one(
        self, bridge_version: str | None, hydro_ids: list[int], refusal: str | None
    ) -> None:
        if refusal is None:
            refuse_positional_case(bridge_version, hydro_ids)
        else:
            with pytest.raises(CaseNumberedByPositionError, match=re.escape(refusal)):
                refuse_positional_case(bridge_version, hydro_ids)

    @pytest.mark.parametrize(
        ("bridge_version", "message"),
        [
            (
                "0.23.0",
                "The case of the baseline run output was converted by version "
                "0.23.0 of the bridge, before 0.24.0, so it numbers its plants by "
                "position, not by plant code.",
            ),
            (
                None,
                "The case of the baseline run output has no readable conversion "
                "record and holds a hydro plant with id 0, so it was converted "
                "before 0.24.0 and numbers its plants by position, not by plant "
                "code.",
            ),
        ],
        ids=["by-version", "by-id-0"],
    )
    def test_the_refusal_says_how_the_case_was_told_apart(
        self, bridge_version: str | None, message: str
    ) -> None:
        with pytest.raises(CaseNumberedByPositionError) as raised:
            refuse_positional_case(
                bridge_version, [0], output="the baseline run output"
            )

        assert str(raised.value) == message


class TestMatchOutputHydros:
    """A run output must hold only hydro ids its case holds."""

    @pytest.mark.parametrize(
        ("case_ids", "output_ids"),
        [({6, 17, 66}, {6, 17, 66}), ({6, 17, 66}, {17}), ({6, 17}, set())],
        ids=["every-plant", "some-plants", "no-hydro-results"],
    )
    def test_output_holding_only_ids_of_the_case_passes(
        self, case_ids: set[int], output_ids: set[int]
    ) -> None:
        match_output_hydros(case_ids, output_ids)

    @pytest.mark.parametrize(
        ("case_ids", "output_ids", "counted"),
        [
            (
                {6, 17, 66},
                {0, 1, 2, 6},
                "3 hydro ids the case does not hold: [0, 1, 2]",
            ),
            (
                {6},
                {0, 1, 2, 3, 4, 5, 7},
                "7 hydro ids the case does not hold: [0, 1, 2, 3, 4]",
            ),
            ({6}, {0, 6}, "1 hydro id the case does not hold: [0]"),
        ],
        ids=["three-stray-ids", "seven-stray-ids", "one-stray-id"],
    )
    def test_the_refusal_counts_the_stray_ids_and_lists_the_first_five(
        self, case_ids: set[int], output_ids: set[int], counted: str
    ) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            match_output_hydros(case_ids, output_ids)

        message = str(raised.value)
        assert counted in message
        assert "run novomodelo on the case again" in message

    def test_the_refusal_names_novomodelo_as_the_remedy(self) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            match_output_hydros({6}, {0})

        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation is not None
        assert "novomodelo" in diagnostic.remediation
        assert "deck" not in diagnostic.remediation
