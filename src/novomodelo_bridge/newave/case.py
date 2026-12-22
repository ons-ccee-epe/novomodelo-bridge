"""Parsed the source model case — read each input file once, cache the result.

``NewaveFiles`` resolves the *paths* of a source-model case; this module adds the
parsing layer on top, so a conversion parses each input file once.

:class:`NewaveCase` wraps a :class:`~novomodelo_bridge.newave.files.NewaveFiles` and
exposes one :func:`functools.cached_property` per input file. The first access
parses via the matching ``inewave`` reader; every later access is free. Required
files return the reader; optional files return ``Reader | None`` (``None`` when
the file is absent), mirroring the ``Path | None`` shape on ``NewaveFiles``.

The underlying paths stay reachable via :attr:`NewaveCase.files`. The large,
single-use ``vazoes.dat`` inflow file is deliberately *not* cached here — its one
consumer reads it straight off ``case.files.vazoes`` so the full inflow history
need not be held for the whole conversion.

In tests, build a case and pre-fill the cached slots so no I/O happens (see the
``make_case`` factory in ``tests/conftest.py``); ``cached_property`` reads from
the instance ``__dict__`` first, so a pre-set value shadows the parse. For this
reason ``NewaveCase`` must stay a plain (non-frozen, non-slotted) dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from inewave.libs.restricoes import Restricoes
from inewave.libs.usinas_hidreletricas import UsinasHidreletricas
from inewave.newave import (
    Adterm,
    Agrint,
    Cadic,
    Clast,
    Confhd,
    Conft,
    Curva,
    Cvar,
    Dger,
    Dsvagua,
    Exph,
    Expt,
    Ghmin,
    Hidr,
    Manutt,
    Micropenalidades,
    Modif,
    Patamar,
    Penalid,
    Re,
    Ree,
    Shist,
    Sistema,
    Term,
    Vazpast,
    VolrefSaz,
)

from novomodelo_bridge.core.pandas_utils import as_frame, require_frame
from novomodelo_bridge.core.repeated_codes import refuse_repeated_codes
from novomodelo_bridge.newave.files import NewaveFiles
from novomodelo_bridge.newave.switches import DgerSwitches

if TYPE_CHECKING:
    import pandas as pd

    from novomodelo_bridge.newave.horizon import StudyHorizon
    from novomodelo_bridge.newave.id_map import NewaveIdMap


def hydro_plant_table(confhd: Confhd) -> pd.DataFrame:
    """``confhd.dat``'s plant table.

    Raises:
        ValueError: the file has no plant table.
        FieldParseError: two rows declare one plant code.
    """
    table = require_frame(confhd.usinas, "hydro plant table in confhd.dat")
    refuse_repeated_codes(
        (int(code) for code in table["codigo_usina"]),
        path="confhd.dat",
        field="NUM",
        entity="hydro plant",
    )
    return table


def thermal_plant_table(conft: Conft) -> pd.DataFrame:
    """``conft.dat``'s plant table.

    Raises:
        ValueError: the file has no plant table.
        FieldParseError: two rows declare one plant code.
    """
    table = require_frame(conft.usinas, "thermal plant table in conft.dat")
    refuse_repeated_codes(
        (int(code) for code in table["codigo_usina"]),
        path="conft.dat",
        field="NUM",
        entity="thermal plant",
    )
    return table


@dataclass
class NewaveCase:
    """A source-model case with each input file parsed once and cached.

    Construct via :meth:`from_directory` in production code. Each property below
    parses the matching file on first access through its ``inewave`` reader and
    caches the reader object on the instance.
    """

    files: NewaveFiles
    study_months: int | None = None
    post_study_months: int | None = None

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        *,
        study_months: int | None = None,
        post_study_months: int | None = None,
    ) -> NewaveCase:
        """Discover and bind the source model files in *directory* (no parsing yet).

        *study_months* is the number of study stages to convert, the deck's own when
        ``None``. *post_study_months* is the number of post-study stages, the deck's
        own when ``None``.
        """
        return cls(
            files=NewaveFiles.from_directory(directory),
            study_months=study_months,
            post_study_months=post_study_months,
        )

    # --- Required files --------------------------------------------------------

    @cached_property
    def dger(self) -> Dger:
        return Dger.read(str(self.files.dger))

    @cached_property
    def confhd(self) -> Confhd:
        return Confhd.read(str(self.files.confhd))

    @cached_property
    def conft(self) -> Conft:
        return Conft.read(str(self.files.conft))

    @cached_property
    def sistema(self) -> Sistema:
        return Sistema.read(str(self.files.sistema))

    @cached_property
    def clast(self) -> Clast:
        return Clast.read(str(self.files.clast))

    @cached_property
    def term(self) -> Term:
        return Term.read(str(self.files.term))

    @cached_property
    def ree(self) -> Ree:
        return Ree.read(str(self.files.ree))

    @cached_property
    def patamar(self) -> Patamar:
        return Patamar.read(str(self.files.patamar))

    @cached_property
    def hidr(self) -> Hidr:
        return Hidr.read(str(self.files.hidr))

    # --- Optional files (None when absent) -------------------------------------

    @cached_property
    def modif(self) -> Modif | None:
        path = self.files.modif
        return Modif.read(str(path)) if path is not None else None

    @cached_property
    def ghmin(self) -> Ghmin | None:
        path = self.files.ghmin
        return Ghmin.read(str(path)) if path is not None else None

    @cached_property
    def penalid(self) -> Penalid | None:
        path = self.files.penalid
        return Penalid.read(str(path)) if path is not None else None

    @cached_property
    def vazpast(self) -> Vazpast | None:
        path = self.files.vazpast
        return Vazpast.read(str(path)) if path is not None else None

    @cached_property
    def dsvagua(self) -> Dsvagua | None:
        path = self.files.dsvagua
        return Dsvagua.read(str(path)) if path is not None else None

    @cached_property
    def curva(self) -> Curva | None:
        path = self.files.curva
        return Curva.read(str(path)) if path is not None else None

    @cached_property
    def expt(self) -> Expt | None:
        path = self.files.expt
        return Expt.read(str(path)) if path is not None else None

    @cached_property
    def exph(self) -> Exph | None:
        path = self.files.exph
        return Exph.read(str(path)) if path is not None else None

    @cached_property
    def manutt(self) -> Manutt | None:
        path = self.files.manutt
        return Manutt.read(str(path)) if path is not None else None

    @cached_property
    def c_adic(self) -> Cadic | None:
        path = self.files.c_adic
        return Cadic.read(str(path)) if path is not None else None

    @cached_property
    def cvar(self) -> Cvar | None:
        path = self.files.cvar
        return Cvar.read(str(path)) if path is not None else None

    @cached_property
    def agrint(self) -> Agrint | None:
        path = self.files.agrint
        return Agrint.read(str(path)) if path is not None else None

    @cached_property
    def re_dat(self) -> Re | None:
        path = self.files.re_dat
        return Re.read(str(path)) if path is not None else None

    @cached_property
    def volref_saz(self) -> VolrefSaz | None:
        path = self.files.volref_saz
        return VolrefSaz.read(str(path)) if path is not None else None

    @cached_property
    def shist(self) -> Shist | None:
        path = self.files.shist
        return Shist.read(str(path)) if path is not None else None

    @cached_property
    def adterm(self) -> Adterm | None:
        path = self.files.adterm
        return Adterm.read(str(path)) if path is not None else None

    @cached_property
    def micropenalidades(self) -> Micropenalidades | None:
        path = self.files.micropenalidades
        return Micropenalidades.read(str(path)) if path is not None else None

    @cached_property
    def restricao_eletrica(self) -> Restricoes | None:
        path = self.files.restricao_eletrica
        return Restricoes.read(str(path)) if path is not None else None

    @cached_property
    def restricao_vazao(self) -> Restricoes | None:
        path = self.files.restricao_vazao
        return Restricoes.read(str(path)) if path is not None else None

    @cached_property
    def restricao_vazao_limites_lpp(self) -> Restricoes | None:
        path = self.files.restricao_vazao_limites_lpp
        return Restricoes.read(str(path)) if path is not None else None

    @cached_property
    def polinjus(self) -> UsinasHidreletricas | None:
        """Downstream-level curve families (``polinjus``), or ``None`` if absent.

        The ``inewave.libs.UsinasHidreletricas`` reader exposes the tailrace
        ``h_jus(q_jus)`` families consumed by novomodelo's FPHA production model — see
        :func:`novomodelo_bridge.newave.converters.tailrace.convert_tailrace_curves`.
        """
        path = self.files.polinjus
        if path is None:
            return None
        return UsinasHidreletricas.read(str(path))

    @cached_property
    def volumes_referencia(self) -> UsinasHidreletricas | None:
        """LIBS reader for the per-period reservoir reference volumes, or
        ``None`` if absent."""
        path = self.files.volumes_referencia
        if path is None:
            return None
        return UsinasHidreletricas.read(str(path))

    @cached_property
    def tratamento_fpha(self) -> UsinasHidreletricas | None:
        """LIBS reader for the FPHA plane-reduction method, or ``None`` if absent."""
        path = self.files.tratamento_fpha
        if path is None:
            return None
        return UsinasHidreletricas.read(str(path))

    @cached_property
    def estacao_bombeamento(self) -> UsinasHidreletricas | None:
        """LIBS reader for pumping station data, or ``None`` if absent."""
        path = self.files.estacao_bombeamento
        if path is None:
            return None
        return UsinasHidreletricas.read(str(path))

    @cached_property
    def estacao_bombeamento_submercado(self) -> UsinasHidreletricas | None:
        """LIBS reader for pumping station submercado mapping, or ``None`` if absent."""
        path = self.files.estacao_bombeamento_submercado
        if path is None:
            return None
        return UsinasHidreletricas.read(str(path))

    # --- Derived state ---------------------------------------------------------

    @property
    def fpha_enabled(self) -> bool:
        """Whether the source model evaluates hydro generation via FPHA (``dger.dat``
        line 96).

        The ``dger.dat`` line reads ``FUNCAO DE PROD. UHE … (=0 FPHA, =1 LINEAR
        GH=rho*Q``, so ``funcao_producao_uhe == 0`` selects FPHA (the convex-hull
        hydro production function) and ``== 1`` selects the linear model
        (``GH = rho·Q``) — the bridge's constant-productivity path. Absent/``None``
        ⇒ linear, the safe default for older cases without the field.
        """
        return self.dger.funcao_producao_uhe == 0

    @cached_property
    def switches(self) -> DgerSwitches:
        """The ``dger.dat`` switches gating optional inputs (cached)."""
        return DgerSwitches.from_dger(self.dger)

    @cached_property
    def horizon(self) -> StudyHorizon:
        """The study-horizon dimensions for this case (cached).

        ``StudyHorizon`` is a frozen dataclass, so the cached instance is safe to
        share across the converters that size their per-stage tables against it.
        """
        from novomodelo_bridge.newave.horizon import study_horizon

        return study_horizon(self.dger, self.study_months, self.post_study_months)

    @cached_property
    def pumping_related_codes(self) -> frozenset[int]:
        """Hydro codes referenced as source or destination by pumping stations.

        Returns the union of ``codigo_usina_origem`` and ``codigo_usina_destino``
        from the pumping stations table; empty when the switch is off or no pumping
        data is available.
        """
        if not self.switches.bombeamento.on:
            return frozenset()
        reader = self.estacao_bombeamento
        if reader is None:
            return frozenset()
        df = as_frame(reader.estacao_bombeamento(df=True))
        if df is None or df.empty:
            return frozenset()
        codes: set[int] = set()
        for col in ("codigo_usina_origem", "codigo_usina_destino"):
            if col in df.columns:
                codes.update(int(c) for c in df[col].dropna())
        return frozenset(codes)

    @property
    def hydro_plants(self) -> pd.DataFrame:
        """:func:`hydro_plant_table` of the cached ``confhd`` reader."""
        return hydro_plant_table(self.confhd)

    @property
    def thermal_plants(self) -> pd.DataFrame:
        """:func:`thermal_plant_table` of the cached ``conft`` reader."""
        return thermal_plant_table(self.conft)

    @property
    def interchange_limits(self) -> pd.DataFrame | None:
        """``sistema.dat``'s interchange maximums, without the ``flag`` 1 records.

        A ``flag`` 1 record is a mandatory minimum interchange; read as a limit,
        it would overwrite the pair's maximum in the same direction.
        """
        limits = self.sistema.limites_intercambio
        return None if limits is None else limits[limits["flag"] == 0]

    @property
    def exph_expansions(self) -> pd.DataFrame | None:
        """The ``exph.dat`` expansions table, or ``None`` without an ``exph.dat``."""
        return self.exph.expansoes if self.exph is not None else None

    @cached_property
    def fictitious_codes(self) -> frozenset[int]:
        """Fictitious hydro codes with pumping exemption applied.

        The one place the case classifies fictitious plants; every helper that
        needs the set takes this value, so the pumping exemption cannot be
        skipped.
        """
        from novomodelo_bridge.newave.plants import fictitious_codes

        return fictitious_codes(
            self.hydro_plants,
            self.hidr.cadastro,
            pumping_related_codes=self.pumping_related_codes,
            exph_df=self.exph_expansions,
        )

    @cached_property
    def displaced_fictitious(self) -> dict[int, int]:
        """Map each filling fictitious plant the case leaves out to the generating
        plant that made it fictitious, which the case leaves out too
        (:func:`plants.displaced_fictitious`).

        The id map and the inflow cascade read this one value.
        """
        from novomodelo_bridge.newave.plants import displaced_fictitious

        return displaced_fictitious(
            self.hydro_plants,
            self.hidr.cadastro,
            fictitious=self.fictitious_codes,
            exph_df=self.exph_expansions,
        )

    @property
    def active_hydros(self) -> pd.DataFrame:
        """The existing hydro rows that enter the Novomodelo LP.

        The canonical "active hydro" set (``plants.active_hydros``): existing
        non-fictitious plants, plus any orphaned FICT reservoir kept as a
        non-generating node (the hidr cadastro is passed so the storage test can
        run), plus any ``NE`` plant carrying an ``exph`` dead-volume filling row
        (the ``exph`` expansions are threaded so the live case admits filling
        plants; a direct ``plants`` caller without ``exph`` admits none). Recomputed
        per access (not cached) — it's a cheap filter and callers may hold their own
        view, so a shared cached DataFrame could alias.
        """
        from novomodelo_bridge.newave.plants import active_hydros

        return active_hydros(
            self.hydro_plants,
            fictitious=self.fictitious_codes,
            exph_df=self.exph_expansions,
        )

    @property
    def active_hydro_codes(self) -> list[int]:
        """``codigo_usina`` of the active hydros (in confhd declaration order)."""
        from novomodelo_bridge.newave.plants import active_hydro_codes

        return active_hydro_codes(
            self.hydro_plants,
            fictitious=self.fictitious_codes,
            exph_df=self.exph_expansions,
        )

    @cached_property
    def idle_hydro_codes(self) -> frozenset[int]:
        """``codigo_usina`` of the confhd.dat plants the case leaves out as
        generating nothing: the fictitious plants, the ``NC`` plants and the
        ``NE`` plants with no row in exph.dat. An ``NE`` plant with unit rows
        but no filling row is left out too, but it generates in NEWAVE once
        its units enter, so it is not idle."""
        from novomodelo_bridge.newave.plants import unit_only_ne_codes

        declared = frozenset(int(code) for code in self.hydro_plants["codigo_usina"])
        left_out = declared - frozenset(self.active_hydro_codes)
        return left_out - unit_only_ne_codes(self.hydro_plants, self.exph_expansions)

    @cached_property
    def id_map(self) -> NewaveIdMap:
        """The canonical the source model→Novomodelo :class:`NewaveIdMap` for this case.

        Built from the cached ``confhd``/``conft``/``sistema``/``ree``/``hidr``
        readers, so it reuses parses already done rather than re-reading the files.

        The case's ``exph`` reader is threaded through, so any ``NE`` plant carrying a
        dead-volume filling row is admitted too.
        """
        from novomodelo_bridge.newave.id_map import build_id_map_from_readers

        return build_id_map_from_readers(
            self.confhd,
            self.conft,
            self.sistema,
            self.ree,
            exph=self.exph,
            fictitious=self.fictitious_codes,
            displaced=self.displaced_fictitious,
        )
