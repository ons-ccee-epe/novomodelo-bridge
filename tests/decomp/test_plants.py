"""Tests for the DECOMP ``UH`` admission predicates (``decomp/plants.py``).

Tier 1 -- pure Python over synthetic frames and the source text.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from novomodelo_bridge.decomp import plants
from novomodelo_bridge.decomp.plants import (
    coupling_only_codes,
    dormant_codes,
    filling_codes,
    operated_uh,
)

_DECOMP_SRC = (
    Path(__file__).resolve().parents[2] / "src" / "novomodelo_bridge" / "decomp"
)
_INLINE_PREDICATE = re.compile(
    r"\[\"(volume_inicial|volume_morto_inicial)\"\]\.(notna|isna)\(\)"
)
_NW_COLUMN = re.compile(r"configuracao_newave")


def _uh(volumes: list[float | None]) -> pd.DataFrame:
    return pd.DataFrame({"codigo_usina": [3, 1, 2], "volume_inicial": volumes})


def test_operated_uh_keeps_the_rows_with_an_initial_volume() -> None:
    uh = _uh([94.7, 96.1, None])

    pd.testing.assert_frame_equal(operated_uh(uh), uh.iloc[:2])


def test_coupling_only_codes_are_the_rows_without_an_initial_volume_in_ascending_order() -> (
    None
):
    assert coupling_only_codes(_uh([94.7, 96.1, None])) == (2,)
    assert coupling_only_codes(_uh([None, 96.1, None])) == (2, 3)


def test_dormant_codes_are_the_nw_rows_in_ascending_order() -> None:
    uh = pd.DataFrame(
        {
            "codigo_usina": [9, 4, 7, 2],
            "configuracao_newave": ["NW", None, " NW ", ""],
            "volume_inicial": [94.7, None, None, 10.0],
        }
    )

    assert dormant_codes(uh) == (7, 9)


def test_dormant_codes_are_empty_without_the_nw_column() -> None:
    assert dormant_codes(_uh([94.7, 96.1, None])) == ()


def _nw_uh() -> pd.DataFrame:
    """Row 5 is operated, row 3 is ``NW`` with no volume, row 4 is
    coupling-only, and row 2 is ``NW`` with a volume of 0.0."""
    return pd.DataFrame(
        {
            "codigo_usina": [5, 3, 4, 2],
            "configuracao_newave": ["", "NW", "", "NW"],
            "volume_inicial": [94.7, None, None, 0.0],
        }
    )


def test_operated_uh_leaves_out_nw_rows() -> None:
    uh = _nw_uh()

    pd.testing.assert_frame_equal(operated_uh(uh), uh.iloc[:1])


def test_converted_codes_are_the_operated_and_nw_codes_in_ascending_order() -> None:
    uh = _nw_uh()

    assert plants.converted_codes(uh) == (2, 3, 5)
    assert plants.converted_uh(uh)["codigo_usina"].tolist() == [5, 3, 2]


def test_coupling_only_codes_leave_out_nw_rows() -> None:
    assert coupling_only_codes(_nw_uh()) == (4,)


def _dead_volume_uh() -> pd.DataFrame:
    """Row 7 gives only a dead volume, row 5 a volume and a dead volume, row 4
    a volume only, row 2 neither."""
    return pd.DataFrame(
        {
            "codigo_usina": [7, 5, 4, 2],
            "configuracao_newave": ["", "", "", ""],
            "volume_inicial": [None, 94.7, 96.1, None],
            "volume_morto_inicial": [60.0, 4.5, None, None],
        }
    )


def test_a_row_with_only_an_initial_dead_volume_is_operated_not_coupling_only() -> None:
    uh = _dead_volume_uh()

    assert operated_uh(uh)["codigo_usina"].tolist() == [7, 5, 4]
    assert plants.converted_codes(uh) == (4, 5, 7)
    assert coupling_only_codes(uh) == (2,)


def test_an_nw_row_with_an_initial_dead_volume_stays_dormant() -> None:
    uh = _dead_volume_uh()
    uh.loc[uh["codigo_usina"] == 7, "configuracao_newave"] = "NW"

    assert dormant_codes(uh) == (7,)
    assert operated_uh(uh)["codigo_usina"].tolist() == [5, 4]
    assert coupling_only_codes(uh) == (2,)


def _filling_uh() -> pd.DataFrame:
    """Rows 3, 1 and 2 give a dead volume (below, below and at the minimum of
    the mapping below); row 4 gives none."""
    return pd.DataFrame(
        {
            "codigo_usina": [3, 1, 2, 4],
            "volume_inicial": [None, None, None, 94.7],
            "volume_morto_inicial": [60.0, 10.0, 100.0, None],
        }
    )


def test_filling_codes_are_the_rows_whose_dead_volume_is_below_the_minimum_in_ascending_order() -> (
    None
):
    minimum = {3: 100.0, 1: 50.0, 2: 100.0}

    assert filling_codes(_filling_uh(), minimum) == (1, 3)


@pytest.mark.parametrize(
    "dead_volume",
    [
        pytest.param(100.0, id="equal"),
        pytest.param(100.0 - 1e-9, id="within-float-noise"),
        pytest.param(120.0, id="above"),
    ],
)
def test_filling_codes_leave_out_a_dead_volume_at_the_minimum(
    dead_volume: float,
) -> None:
    uh = pd.DataFrame(
        {
            "codigo_usina": [2],
            "volume_inicial": [None],
            "volume_morto_inicial": [dead_volume],
        }
    )

    assert filling_codes(uh, {2: 100.0}) == ()


def test_filling_codes_leave_out_nw_rows() -> None:
    uh = _filling_uh()
    uh["configuracao_newave"] = ["NW", "", "", ""]

    assert filling_codes(uh, {1: 50.0, 2: 100.0}) == (1,)


def test_filling_codes_are_empty_without_the_dead_volume_column() -> None:
    assert filling_codes(_uh([94.7, 96.1, None]), {}) == ()


def test_filling_codes_refuse_a_row_with_no_minimum_storage() -> None:
    with pytest.raises(ValueError, match="no minimum storage given for UH plant 1"):
        filling_codes(_filling_uh(), {3: 100.0, 2: 100.0})


def test_no_other_decomp_module_compares_configuracao_newave() -> None:
    sites = [
        f"{path.relative_to(_DECOMP_SRC)}:{number}"
        for path in sorted(_DECOMP_SRC.rglob("*.py"))
        if path != _DECOMP_SRC / "plants.py"
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if _NW_COLUMN.search(line)
    ]

    assert sites == []


def test_no_other_decomp_module_filters_uh_rows_on_the_initial_volume() -> None:
    sites = [
        f"{path.relative_to(_DECOMP_SRC)}:{number}"
        for path in sorted(_DECOMP_SRC.rglob("*.py"))
        if path != _DECOMP_SRC / "plants.py"
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if _INLINE_PREDICATE.search(line)
    ]

    assert sites == []
