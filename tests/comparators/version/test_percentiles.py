"""The baseline's percentile bands on the candidate's ids and line directions."""

from __future__ import annotations

import polars as pl

from novomodelo_bridge.comparators.version.alignment import AlignedPair
from novomodelo_bridge.comparators.version.percentiles import (
    in_candidate_direction,
    on_candidate_ids,
)


def _bands(entity_ids: list[int], variable: str = "generation_mw") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "entity_id": entity_ids,
            "stage_id": [0] * len(entity_ids),
            f"{variable}_p10": [10.0 * (i + 1) for i in range(len(entity_ids))],
            f"{variable}_p50": [20.0 * (i + 1) for i in range(len(entity_ids))],
            f"{variable}_p90": [30.0 * (i + 1) for i in range(len(entity_ids))],
        }
    )


class TestOnCandidateIds:
    def test_a_paired_entity_takes_the_candidate_id_and_keeps_its_values(self) -> None:
        frame = on_candidate_ids(_bands([0, 1]), [AlignedPair("FURNAS", 1, 100)])

        assert frame["entity_id"].to_list() == [100]
        assert frame["generation_mw_p50"].to_list() == [40.0]

    def test_an_entity_the_candidate_lacks_is_dropped(self) -> None:
        frame = on_candidate_ids(_bands([0, 1]), [AlignedPair("FURNAS", 0, 100)])

        assert frame["entity_id"].to_list() == [100]

    def test_ids_that_overlap_between_the_runs_are_not_chained(self) -> None:
        pairs = [AlignedPair("A", 0, 1), AlignedPair("B", 1, 0)]

        frame = on_candidate_ids(_bands([0, 1]), pairs)

        assert frame["entity_id"].to_list() == [1, 0]

    def test_a_frame_that_was_not_read_stays_empty(self) -> None:
        assert on_candidate_ids(pl.DataFrame(), [AlignedPair("A", 0, 1)]).is_empty()


class TestInCandidateDirection:
    def test_a_reversed_line_exchanges_its_negated_tails(self) -> None:
        frame = in_candidate_direction(_bands([0, 1], "net_flow_mw"), [1])

        reversed_line = frame.filter(pl.col("entity_id") == 1).row(0, named=True)
        assert reversed_line["net_flow_mw_p10"] == -60.0
        assert reversed_line["net_flow_mw_p50"] == -40.0
        assert reversed_line["net_flow_mw_p90"] == -20.0

    def test_a_line_in_the_same_direction_is_left_as_read(self) -> None:
        bands = _bands([0, 1], "net_flow_mw")

        frame = in_candidate_direction(bands, [1])

        assert frame.filter(pl.col("entity_id") == 0).equals(
            bands.filter(pl.col("entity_id") == 0)
        )

    def test_no_reversed_line_returns_the_frame(self) -> None:
        bands = _bands([0], "net_flow_mw")

        assert in_candidate_direction(bands, []).equals(bands)

    def test_a_frame_that_was_not_read_stays_empty(self) -> None:
        assert in_candidate_direction(pl.DataFrame(), [0]).is_empty()
