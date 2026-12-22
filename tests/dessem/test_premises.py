"""Tests for dessem/exporters/fcf/premises.py."""

from novomodelo_bridge.dessem.exporters.fcf.core.premises import (
    P1,
    P2,
    P3,
    P4,
    P5,
    P11,
    P12,
    P14,
    P17,
    P18,
    P19,
    P20,
    P21,
    P22,
    P23,
    P24,
    P25,
    PREMISES,
)


class TestPremises:
    """Test the PREMISES tuple and individual premise constants."""

    def test_premises_count(self) -> None:
        """PREMISES contains exactly 25 premises."""
        assert len(PREMISES) == 25

    def test_premises_are_strings(self) -> None:
        """All premises are non-empty strings."""
        for premise in PREMISES:
            assert isinstance(premise, str)
            assert len(premise) > 10

    def test_p1_mentions_zeros(self) -> None:
        """P1 mentions the zero-filled physical records."""
        assert "zeros" in P1.lower() or "zero" in P1.lower()

    def test_p3_mentions_travel_time(self) -> None:
        """P3 mentions travel-time or n_utv."""
        assert "travel" in P3.lower() or "n_utv" in P3.lower()

    def test_p2_exempts_pi_gnl_from_the_division(self) -> None:
        assert "pi_gnl" in P2 and "MWh" in P2

    def test_p4_is_not_dormant(self) -> None:
        assert "DORMANT" not in P4

    def test_p5_is_not_dormant(self) -> None:
        assert "DORMANT" not in P5

    def test_p11_states_the_committed_gnl_cost(self) -> None:
        assert P11.startswith("P11: ")
        assert "geracao_termica_minima_gerada_gnl holds" in P11
        assert "cost_per_mwh" in P11
        assert "sunk" in P11
        assert "embeds the constant term" not in P11

    def test_p11_keeps_the_four_zero_parcels(self) -> None:
        for name in (
            "parcela_custo_geracao_termica_minima",
            "parcela_custo_contrato_importacao_minimo",
            "parcela_custo_contrato_exportacao_minimo",
            "geracao_termica_minima_sinalizada_gnl",
        ):
            assert name in P11

    def test_p12_states_the_block_hours(self) -> None:
        assert "hours" in P12

    def test_p14_prices_the_delivery_decided_in_the_first_stage(self) -> None:
        assert "first stage" in P14
        assert "second stage" not in P14

    def test_p14_divides_by_the_hours_of_the_delivery_itself(self) -> None:
        assert "own hours" in P14

    def test_p14_writes_an_exact_zero_unchanged_without_a_warning(self) -> None:
        assert "exact zero is written unchanged" in P14
        assert "unchanged with a warning" not in P14

    def test_p12_splits_decomps_mean_month_after_the_study_by_cortesh(self) -> None:
        assert "month after the study" in P12
        assert "DECOMP's mean month of 730.5 h" in P12
        assert "calendar hours" not in P12
        assert "duration share for that month in the deck's cortesh.dat" in P12
        assert "delivery stage" not in P12

    def test_p12_refuses_a_gnl_deck_without_the_shares_it_needs(self) -> None:
        assert "read only when the deck has GNL plants" in P12
        assert "refused if the deck holds none" in P12

    def test_p14_states_the_drop_without_folding_it_into_the_intercept(self) -> None:
        assert "intercept" in P14
        assert "counted" in P14

    def test_p17_writes_the_rhs_in_useful_volume_from_each_plants_minimum(
        self,
    ) -> None:
        assert "useful volume" in P17
        assert "intercept" in P17
        assert "reservoir.min_storage_hm3" in P17
        assert "system/hydros.json" in P17
        assert "before P2's division" in P17
        assert "run-of-river" in P17
        assert "P16" in P17

    def test_p17_measures_a_reservoir_from_the_minimum_in_force_at_its_stage(
        self,
    ) -> None:
        assert "in force" in P17
        assert "AC VOLMIN" in P17

    def test_p17_takes_the_locked_storage_of_the_pool_stage(self) -> None:
        assert (
            "constraints/hydro_bounds.parquet holds its storage at one value on "
            "each stage of the study, a value that may change between stages, "
            "while system/hydros.json declares a wider range, it takes the value "
            "of the stage the cut's pool belongs to"
        ) in P17
        assert "at every stage" not in P17
        assert "dated" not in P17

    def test_premises_numbered_correctly(self) -> None:
        """Each premise starts with its number (P1, P2, etc.)."""
        for i, premise in enumerate(PREMISES, start=1):
            assert premise.startswith(f"P{i}:"), (
                f"Premise {i} should start with 'P{i}:'"
            )

    def test_infofcf_premises_are_numbered_from_p18(self) -> None:
        for number, premise in enumerate((P18, P19, P20, P21, P22), start=18):
            assert premise.startswith(f"P{number}: ")
        assert "SB" in P18
        assert "P6" in P18

    def test_p19_durpat_takes_the_month_after_the_study_as_reg9(self) -> None:
        assert "month after the study" in P19
        assert "P12" in P19
        assert "last study stage" not in P19

    def test_p20_gterf_is_the_first_stage_decision_for_the_priced_delivery(
        self,
    ) -> None:
        assert "first study stage decides" in P20
        assert "P14" in P20
        assert "anticipated lanes" in P20
        assert "gets 0.0" in P20
        assert "last study stage" not in P20

    def test_infofcf_premises_hold_no_internal_reference(self) -> None:
        for premise in (P18, P19, P20, P21, P22, P23, P24, P25):
            for token in ("epic", "ticket", "plans/", "/home"):
                assert token not in premise.lower()

    def test_ptoper_premises_follow_the_infofcf_ones(self) -> None:
        assert P23.startswith("P23: ")
        assert P24.startswith("P24: ")
        assert PREMISES[-3:-1] == (P23, P24)

    def test_p23_never_reads_a_dessem_deck(self) -> None:
        assert "never reads a DESSEM deck" in P23
        assert "first study stage's start date" in P23
        assert "no ptoper.dat" in P23

    def test_p24_weights_by_probability_and_hours(self) -> None:
        assert "probability-weighted mean over the scenarios" in P24
        assert "weighted by their hours" in P24
        assert "first study stage" in P24
        assert "deleted before mapcut" in P24

    def test_p25_prices_the_gterf_generation_for_a_whole_month(self) -> None:
        assert P25.startswith("P25: ")
        assert PREMISES[-1] == P25
        assert "P20 GTERF generation" in P25
        assert "hours as P12 gives them" in P25
        assert "refused when cortesh.dat gives no shares" in P25
        assert "share of the month's" in P25
        assert "every stage does when infofcf.dat is not written" in P25

    def test_p11_leaves_the_signalled_cost_to_p25(self) -> None:
        assert "P25 signalled cost" in P11
