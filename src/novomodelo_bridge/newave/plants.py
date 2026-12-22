"""Canonical definition of "which hydro plants are in the Novomodelo case".

The source model's ``confhd.dat`` lists every hydro the study knows about, tagged by
``usina_existente`` (``EX`` and ``EE`` = in operation, ``NE``/``NC`` = not yet
built) and including *fictitious* accounting plants. The *LP candidates*
(:func:`lp_candidates`) are the in-service plants and the ``NE`` plants that
fill their dead volume; the non-fictitious ones become LP variables in Novomodelo.

A plant is identified as **fictitious structurally**, not by the ``FICT.`` name
prefix: a fictitious accounting twin shares its inflow gauge (``posto``) with a
real generating plant and itself has zero productivity (``produtibilidade_especifica ==
0``). In the source model's full decks each ``FICT.*`` plant pairs with its real twin on
the same posto, so the structural rule flags exactly the same plants as the prefix — but
it is robust to the naming convention and, crucially, a plant orphaned by a
REE/subsystem reduction (no generating posto-mate left) is **not** fictitious and stays
in the LP as a ρ=0 routing/regulation reservoir. This unifies "is it fictitious" with
"should we keep an orphaned twin" into one rule.

These helpers are the one home for that filter. They are pure functions over an
already-read ``Confhd.usinas`` DataFrame
plus the ``Hidr.cadastro`` (for the productivity test); they do **not** read
files. :func:`fictitious_codes` classifies; the case computes it once
(``NewaveCase.fictitious_codes``) and every other helper takes that set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

# Productivity at or below this is treated as "no generation" (the source model FICT
# accounting plants carry produtibilidade_especifica == 0 exactly).
_RHO_COL = "produtibilidade_especifica"

#: ``usina_existente`` values that put a plant in the LP from stage 0. ``EE``
#: ("existente em expansão") is already in operation and only gains machines
#: later, so narrowing this to ``EX`` drops a real plant and silently rewires
#: the cascade around it (:func:`lp_candidates`).
IN_SERVICE_STATUSES = ("EX", "EE")


def _is_in_service(confhd_df: pd.DataFrame) -> pd.Series:
    """Boolean mask over *confhd_df* of the rows whose status is in service."""
    return (
        confhd_df["usina_existente"].astype(str).str.strip().isin(IN_SERVICE_STATUSES)
    )


def lp_candidates(
    confhd_df: pd.DataFrame, filling_codes: AbstractSet[int]
) -> pd.DataFrame:
    """Return the in-service and *filling_codes* rows, fictitious ones included,
    in confhd declaration order.

    *filling_codes* are the ``NE`` codes admitted beside the in-service rows.
    """
    filling = confhd_df["codigo_usina"].isin(filling_codes)
    return confhd_df[_is_in_service(confhd_df) | filling]


def fictitious_codes(
    confhd_df: pd.DataFrame,
    cadastro: pd.DataFrame,
    *,
    pumping_related_codes: AbstractSet[int],
    exph_df: pd.DataFrame | None,
) -> frozenset[int]:
    """Return codes of the LP candidates that are fictitious accounting nodes.

    Structural rule: a candidate is fictitious iff it generates nothing
    (``produtibilidade_especifica == 0``) **and** shares its ``posto`` with
    another candidate that does generate (ρ > 0). The generating twin owns
    the inflow; the ρ=0 twin is the accounting node.

    A filling plant is fictitious beside a generating :func:`unit_only_ne_codes`
    plant too: the source model runs that twin, though the case leaves it out
    (:func:`displaced_fictitious`).

    A ρ=0 plant whose posto carries no generator is **not** fictitious — it is a real
    regulation reservoir (the source model has these, e.g. GUARAPIRANGA/BILLINGS) or a
    twin orphaned by a reduction (e.g. ``FICT.MAUA`` once ``MAUA`` is filtered out), and
    it stays in the LP.

    Plants in *pumping_related_codes* (the source or destination of a pumping
    station) are never fictitious: they are pumped-storage reservoirs that stay
    in the model even with zero productivity.

    Returns an empty set when the productivity (``cadastro``) or ``posto`` data
    needed for the test is unavailable.
    """
    if (
        "usina_existente" not in confhd_df.columns
        or "posto" not in confhd_df.columns
        or cadastro.empty
        or _RHO_COL not in cadastro.columns
    ):
        return frozenset()  # data needed for the structural test is unavailable
    filling, unit_only, rho, posto, twin_at = _structure(confhd_df, cadastro, exph_df)
    generating = {c for c, r in rho.items() if r > 0.0}
    candidate_postos = {posto[c] for c in generating - unit_only}
    fict = {
        c
        for c, r in rho.items()
        if r == 0.0
        and c not in unit_only
        and (posto[c] in candidate_postos or (c in filling and posto[c] in twin_at))
    }

    return frozenset(fict - pumping_related_codes)


class _Structure(NamedTuple):
    """The data of the structural test.

    *twin_at* maps a posto to its generating :func:`unit_only_ne_codes` plant,
    the highest-coded when several share it.
    """

    filling: set[int]
    unit_only: set[int]
    rho: dict[int, float]
    posto: dict[int, int]
    twin_at: dict[int, int]


def _structure(
    confhd_df: pd.DataFrame, cadastro: pd.DataFrame, exph_df: pd.DataFrame | None
) -> _Structure:
    """Read the productivity and posto of the LP candidates once, so that
    :func:`fictitious_codes` and :func:`displaced_fictitious` take the pairing
    of a filling plant with its unit-only twin from one place."""
    filling = filling_hydro_codes(confhd_df, exph_df)
    unit_only = unit_only_ne_codes(confhd_df, exph_df)
    rho: dict[int, float] = {}
    posto: dict[int, int] = {}
    for _, row in lp_candidates(confhd_df, filling | unit_only).iterrows():
        code = int(row["codigo_usina"])
        if code not in cadastro.index or pd.isna(row["posto"]):
            continue  # no geometry or gauge → can't classify; treat as real
        rho[code] = float(cadastro.loc[code, _RHO_COL])
        posto[code] = int(row["posto"])
    twin_at = {posto[c]: c for c in sorted(unit_only & rho.keys()) if rho[c] > 0.0}
    return _Structure(filling, unit_only, rho, posto, twin_at)


def filling_hydro_codes(
    confhd_df: pd.DataFrame, exph_df: pd.DataFrame | None
) -> set[int]:
    """Return codes of ``NE`` plants that carry an ``exph`` dead-volume filling row.

    A future (``usina_existente == "NE"``) plant is *admitted* into the Novomodelo LP iff
    its ``codigo_usina`` appears in *exph_df* with a non-null
    ``data_inicio_enchimento`` — the filling schedule lives on the first ``exph`` row
    per plant, while unit rows carry ``NaT`` there. ``NC`` plants and bare ``NE``
    plants (no filling row) are **not** admitted.

    Returns an empty set when *exph_df* is ``None``/empty or when the columns needed
    for the test (``usina_existente`` on confhd, ``codigo_usina`` /
    ``data_inicio_enchimento`` on exph) are unavailable — never raises, mirroring
    :func:`fictitious_codes`'s defensive empty-set behaviour.
    """
    if (
        exph_df is None
        or exph_df.empty
        or "usina_existente" not in confhd_df.columns
        or "codigo_usina" not in exph_df.columns
        or "data_inicio_enchimento" not in exph_df.columns
    ):
        return set()
    ne_codes = {
        int(code)
        for code in confhd_df.loc[confhd_df["usina_existente"] == "NE", "codigo_usina"]
    }
    filling_rows = exph_df.loc[
        exph_df["data_inicio_enchimento"].notna(), "codigo_usina"
    ]
    filling = {int(code) for code in filling_rows}
    return ne_codes & filling


def unit_only_ne_codes(
    confhd_df: pd.DataFrame, exph_df: pd.DataFrame | None
) -> set[int]:
    """Return codes of ``NE`` plants with ``exph`` unit rows but no filling row.

    NEWAVE runs such a plant once its units enter, but the Novomodelo LP does not
    admit it (:func:`filling_hydro_codes`). Returns an empty set when *exph_df* is
    ``None`` or lacks ``codigo_usina``, or confhd lacks ``usina_existente``.
    """
    if (
        exph_df is None
        or "codigo_usina" not in exph_df.columns
        or "usina_existente" not in confhd_df.columns
    ):
        return set()
    ne_codes = {
        int(code)
        for code in confhd_df.loc[confhd_df["usina_existente"] == "NE", "codigo_usina"]
    }
    listed = {int(code) for code in exph_df["codigo_usina"]}
    return (ne_codes & listed) - filling_hydro_codes(confhd_df, exph_df)


def active_hydros(
    confhd_df: pd.DataFrame,
    *,
    fictitious: AbstractSet[int],
    exph_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return the non-fictitious hydro rows that enter the Novomodelo LP.

    The :func:`lp_candidates` minus *fictitious* (the case's
    :func:`fictitious_codes`), in confhd declaration order. With
    ``exph_df is None`` no ``NE`` plant is admitted.
    """
    candidates = lp_candidates(confhd_df, filling_hydro_codes(confhd_df, exph_df))
    return candidates[~candidates["codigo_usina"].isin(fictitious)]


def active_hydro_codes(
    confhd_df: pd.DataFrame,
    *,
    fictitious: AbstractSet[int],
    exph_df: pd.DataFrame | None = None,
) -> list[int]:
    """Return ``codigo_usina`` of the active hydros in declaration order."""
    active = active_hydros(confhd_df, fictitious=fictitious, exph_df=exph_df)
    return [int(code) for code in active["codigo_usina"]]


def displaced_fictitious(
    confhd_df: pd.DataFrame,
    cadastro: pd.DataFrame,
    *,
    fictitious: AbstractSet[int],
    exph_df: pd.DataFrame | None,
) -> dict[int, int]:
    """Map each filling *fictitious* plant whose posto no active plant carries to
    the generating :func:`unit_only_ne_codes` plant that made it fictitious.

    Such a plant is no inflow node: the case holds neither twin, so counting it
    would take its posto's inflow from the plant below and give it to nobody.
    """
    if not fictitious:
        return {}
    structure = _structure(confhd_df, cadastro, exph_df)
    displaced = structure.filling & fictitious
    if not displaced:
        return {}
    active = active_hydros(confhd_df, fictitious=fictitious, exph_df=exph_df)
    posto_of = confhd_df.set_index("codigo_usina")["posto"]
    carried = set(active["posto"].dropna())
    return {
        code: structure.twin_at[posto_of[code]]
        for code in sorted(displaced)
        if posto_of[code] not in carried and posto_of[code] in structure.twin_at
    }
