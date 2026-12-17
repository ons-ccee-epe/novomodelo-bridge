"""Tests for :mod:`novomodelo_bridge.core.case_identity`: a deck and a case are
paired by name, so a case numbered by deck code and one numbered by position
both read; a case of another deck is refused, and so is a run output holding
hydro ids its case does not hold."""

from __future__ import annotations

import pytest

from novomodelo_bridge.core.case_identity import (
    CaseIds,
    EntityNames,
    match_output_hydros,
    name_key,
    pair_by_name,
)
from novomodelo_bridge.core.errors import (
    CaseIdentityError,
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
    def test_two_deck_hydros_of_one_name_are_refused(self) -> None:
        deck = EntityNames(hydros={1: "CAMARGOS", 2: "camargos "})

        with pytest.raises(RepeatedEntityNameError) as raised:
            pair_by_name(deck, EntityNames(hydros={0: "CAMARGOS", 1: "X"}))

        message = str(raised.value)
        assert (
            "the deck gives one name to more than one hydro plant: 'CAMARGOS'"
            in message
        )
        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation is not None
        assert "name of its own" in diagnostic.remediation

    def test_two_case_thermals_of_a_deck_name_are_refused(self) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros,
            thermals={0: "ANGRA 1", 1: "ANGRA 1", 2: "LINHARES"},
        )

        with pytest.raises(
            RepeatedEntityNameError,
            match="the case gives one name to more than one thermal plant: 'ANGRA 1'",
        ):
            pair_by_name(_DECK, case)

    def test_two_deck_buses_of_one_name_are_refused(self) -> None:
        deck = EntityNames(hydros=_DECK.hydros, buses={1: "SE", 2: "SE"})

        with pytest.raises(RepeatedEntityNameError, match="more than one bus: 'SE'"):
            pair_by_name(deck, _POSITION_CASE)

    def test_a_repeated_case_name_the_deck_lacks_is_not_paired_and_passes(
        self,
    ) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros,
            thermals={**_POSITION_CASE.thermals, 7: "AUX", 8: "AUX"},
        )

        assert pair_by_name(_DECK, case).thermals == {13: 0, 86: 1, 224: 2}


class TestUnpairedThermalsAndBuses:
    def test_a_deck_thermal_the_case_lacks_is_refused_naming_it(self) -> None:
        deck = EntityNames(
            hydros=_DECK.hydros, thermals={**_DECK.thermals, 300: "NOVA"}
        )

        with pytest.raises(CaseIdentityError) as raised:
            pair_by_name(deck, _POSITION_CASE)

        assert str(raised.value) == (
            "the thermal plant names differ between the case and the deck: the "
            "deck converts 1 thermal plant the case does not hold; names only "
            "the deck holds: ['NOVA']"
        )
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

    def test_a_deck_bus_the_case_lacks_is_refused_naming_it(self) -> None:
        case = EntityNames(
            hydros=_POSITION_CASE.hydros,
            buses={i: n for i, n in _POSITION_CASE.buses.items() if n != "IV"},
        )

        with pytest.raises(CaseIdentityError) as raised:
            pair_by_name(_DECK, case)

        assert str(raised.value) == (
            "the bus names differ between the case and the deck: the deck "
            "converts 1 bus the case does not hold; names only the deck holds: "
            "['IV']"
        )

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


class TestMatchOutputHydros:
    """A run output must hold only hydro ids its case holds."""

    def test_output_of_the_case_passes(self) -> None:
        match_output_hydros({6, 17, 66}, {6, 17, 66})

    def test_output_of_some_of_the_plants_passes(self) -> None:
        match_output_hydros({6, 17, 66}, {17})

    def test_output_without_hydro_results_passes(self) -> None:
        match_output_hydros({6, 17}, set())

    def test_output_from_an_earlier_conversion_asks_to_run_novomodelo_again(
        self,
    ) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            match_output_hydros({6, 17, 66}, {0, 1, 2, 6})

        message = str(raised.value)
        assert "3 hydro ids the case does not hold: [0, 1, 2]" in message
        assert "run novomodelo on the case again" in message

    def test_the_refusal_counts_every_stray_id_and_lists_the_first_five(
        self,
    ) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            match_output_hydros({6}, {0, 1, 2, 3, 4, 5, 7})

        assert "7 hydro ids the case does not hold: [0, 1, 2, 3, 4]" in str(
            raised.value
        )

    def test_one_stray_id_is_counted_in_the_singular(self) -> None:
        with pytest.raises(CaseIdentityError, match="1 hydro id the case does not"):
            match_output_hydros({6}, {0, 6})

    def test_the_refusal_names_novomodelo_as_the_remedy(self) -> None:
        with pytest.raises(CaseIdentityError) as raised:
            match_output_hydros({6}, {0})

        diagnostic = diagnostic_from_exception(raised.value, context="Comparison")
        assert diagnostic.code == "case-deck-mismatch"
        assert diagnostic.remediation is not None
        assert "novomodelo" in diagnostic.remediation
        assert "deck" not in diagnostic.remediation
