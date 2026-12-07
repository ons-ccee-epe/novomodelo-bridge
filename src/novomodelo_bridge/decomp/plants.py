"""Canonical definition of "which ``UH`` rows become hydros in the Novomodelo case".

Every ``UH`` row is dormant, operated or coupling-only, and two further sets
are drawn from those:

- *dormant*: the row is marked ``NW``, with nulls read as blank and blanks
  stripped. DECOMP does not operate the plant but NEWAVE does, so the boundary
  cuts carry its terms; the case converts it as a hydro that enters after the
  horizon. Neither the initial volume nor the initial dead volume is read: a
  dormant row may carry either.
- *operated*: the row carries an initial volume or an initial dead volume
  (``UH`` field 8, which makes DECOMP ignore the initial volume) and is not
  dormant. DECOMP operates it, and the case converts it as a hydro.
- *filling*: an operated row whose initial dead volume lies below the plant's
  minimum storage; the plant fills its dead volume before it produces.
- *converted*: the operated and the dormant rows. Identity, topology, state
  and inflow data are written for every converted plant; operation data only
  for the operated ones.
- *coupling-only*: the row has neither an initial volume nor an initial dead
  volume and is not dormant. DECOMP keeps it only for the coupling with
  NEWAVE, so the case leaves it out.

These helpers are the one home for that rule. They are pure functions over an
already-read, non-empty ``UH`` DataFrame (``as_frame(dadger.uh(df=True))``); they
do **not** read files, and handling a missing or empty frame stays with each
caller.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from novomodelo_bridge.core.tolerances import floats_differ

#: The storage (hm³) DECOMP's ``NW`` plants start at, whatever their ``UH`` record gives.
NW_STORAGE_HM3 = 0.0


def _is_dormant(uh: pd.DataFrame) -> pd.Series:
    if "configuracao_newave" not in uh.columns:
        return pd.Series(False, index=uh.index)
    return uh["configuracao_newave"].astype(str).str.strip() == "NW"


def _has_initial_state(uh: pd.DataFrame) -> pd.Series:
    filled = uh["volume_inicial"].notna()
    if "volume_morto_inicial" in uh.columns:
        filled |= uh["volume_morto_inicial"].notna()
    return filled


def operated_uh(uh: pd.DataFrame) -> pd.DataFrame:
    """The non-dormant rows carrying an initial volume or an initial dead volume,
    in the frame's order."""
    return uh[_has_initial_state(uh) & ~_is_dormant(uh)]


def converted_uh(uh: pd.DataFrame) -> pd.DataFrame:
    """The operated and the dormant rows, in the frame's order."""
    return uh[_has_initial_state(uh) | _is_dormant(uh)]


def converted_codes(uh: pd.DataFrame) -> tuple[int, ...]:
    """The ascending codes of the operated and the dormant rows."""
    return tuple(sorted(int(c) for c in converted_uh(uh)["codigo_usina"]))


def coupling_only_codes(uh: pd.DataFrame) -> tuple[int, ...]:
    """The ascending codes of the non-dormant rows with neither an initial volume
    nor an initial dead volume."""
    rows = uh[~_has_initial_state(uh) & ~_is_dormant(uh)]
    return tuple(sorted(int(c) for c in rows["codigo_usina"]))


def dormant_codes(uh: pd.DataFrame) -> tuple[int, ...]:
    """The ascending codes of the rows marked ``NW``; a frame without the marker column has none."""
    return tuple(sorted(int(c) for c in uh[_is_dormant(uh)]["codigo_usina"]))


def filling_codes(
    uh: pd.DataFrame, minimum_storage_hm3: Mapping[int, float]
) -> tuple[int, ...]:
    """The ascending codes of the operated rows whose initial dead volume lies below
    the plant's minimum storage (hm³); a frame without the dead-volume column has none.

    A dead volume equal to the minimum within float noise is not below it.

    Raises:
        ValueError: ``minimum_storage_hm3`` lacks the code of an operated row that
            gives an initial dead volume.
    """
    if "volume_morto_inicial" not in uh.columns:
        return ()
    rows = operated_uh(uh)
    rows = rows[rows["volume_morto_inicial"].notna()]
    filling: list[int] = []
    for raw_code, dead_volume in zip(
        rows["codigo_usina"], rows["volume_morto_inicial"], strict=True
    ):
        code = int(raw_code)
        if code not in minimum_storage_hm3:
            raise ValueError(f"no minimum storage given for UH plant {code}")
        minimum = minimum_storage_hm3[code]
        if dead_volume < minimum and floats_differ(float(dead_volume), minimum):
            filling.append(code)
    return tuple(sorted(filling))
