"""Generic constraints converter: VminOP (minimum stored energy) from curva.dat
and electric constraints from restricao-eletrica.csv.

Converts the source model minimum stored energy constraints into Novomodelo generic
constraints. Each REE with entries in ``curva.dat`` becomes one generic constraint,
bounded on every curve stage, whose expression bounds the REE's useful stored energy
(MWh) — the ``hydro_useful_volume_final`` of its reservoirs weighted by novomodelo's
integrated accumulated productivity in MWh/hm³ — from below by the curve fraction of
its maximum useful stored energy (:mod:`novomodelo_bridge.core.stored_energy`).

Electric constraints from ``restricao-eletrica.csv`` (discovered via
``indices.csv``) and ``re.dat`` are converted into Novomodelo generic constraints:
each formula translated into novomodelo's vocabulary and ids by the shared
:class:`~novomodelo_bridge.core.electrical_translate.Translator`, and each
``re.dat`` plant set as the sum of its plants' ``hydro_generation``.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    exception_reason,
    unreadable_file_diagnostic,
)
from novomodelo_bridge.core.electrical_language import (
    PEQ_PREFIX,
    Call,
    MalformedElectricalExpression,
    Node,
    Number,
    Param,
    iter_nodes,
    parse_expression,
)
from novomodelo_bridge.core.electrical_translate import (
    ENTITY_KINDS,
    EntityTables,
    NamedText,
    OutsideHit,
    Translation,
    Translator,
    load_term_diagnostic,
    parse_in_context,
    reference_code,
    reject_cycles,
    restriction_formula_name,
    translate_flow_formula,
)
from novomodelo_bridge.core.errors import (
    BridgeError,
    FieldParseError,
    SourceFileError,
    UnsupportedSourceError,
)
from novomodelo_bridge.core.generic_constraint_builder import (
    ConstraintIdAllocator,
    GenericConstraintBuilder,
    GenericConstraintResult,
    Slot,
    hard_slack,
    is_bounded,
    soft_slack,
)
from novomodelo_bridge.core.generic_constraint_format import render_expression
from novomodelo_bridge.core.libs_index import unread_lines_diagnostic
from novomodelo_bridge.core.outside_terms import OutsideTerm
from novomodelo_bridge.core.pandas_utils import as_float, as_int, as_timestamp, is_na
from novomodelo_bridge.core.productivity import (
    compute_productivity,
    stored_energy_productivity,
)
from novomodelo_bridge.core.stored_energy import (
    StoredEnergyShare,
    cascade_share,
    stored_energy_floor,
)
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.hydro import _apply_permanent_overrides
from novomodelo_bridge.newave.converters.network import (
    deficit_curves,
    hard_tier_cost,
    line_ids,
    rhq_slack_cost,
)
from novomodelo_bridge.newave.converters.pumping import (
    pumping_station_id_map,
    read_pumping_inputs,
)
from novomodelo_bridge.newave.id_map import NewaveIdMap
from novomodelo_bridge.newave.plants import active_hydros
from novomodelo_bridge.newave.switches import switch_off_diagnostic
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping
    from collections.abc import Set as AbstractSet

    from inewave.libs.restricoes import Restricoes
    from inewave.newave import Agrint

    from novomodelo_bridge.newave.horizon import StudyHorizon

_LOG = logging.getLogger(__name__)

_CATEGORY = "Special constraints"

_VMINOP_DEFAULT_PENALTY = 1000.0


@dataclass
class _VminopSkip:
    """One REE whose curva.dat VminOP entry could not be expressed."""

    ree_code: int
    ree_name: str
    reason: str


@dataclass
class _VminopPenaltyClamp:
    """One REE whose curva.dat VminOP penalty was <= 0 and clamped to 1000.0."""

    ree_code: int
    ree_name: str
    declared: float
    applied: float


_TermSkipKind = Literal["hydro-idle", "hydro-unmapped", "thermal-unmapped", "no-line"]

_TERM_SKIP_CAUSE: dict[_TermSkipKind, OutsideTerm] = {
    "hydro-idle": OutsideTerm.NOT_GENERATING,
    "hydro-unmapped": OutsideTerm.ABSENT,
    "thermal-unmapped": OutsideTerm.ABSENT,
    "no-line": OutsideTerm.NO_LINE,
}


@dataclass
class _ElectricTermSkip:
    """One electric-constraint term on an entity outside the case, treated
    by its cause (:data:`_TERM_SKIP_CAUSE`): a *hydro-idle* plant of
    confhd.dat the case leaves out or a *no-line* subsystem pair leaves out
    only the term; an *-unmapped* plant leaves out the whole constraint."""

    constraint_code: int
    kind: _TermSkipKind
    source: Literal["restricao-eletrica.csv", "re.dat"]
    plant_code: int | None = None
    sys_from: int | None = None
    sys_to: int | None = None

    @property
    def drops_constraint(self) -> bool:
        return _TERM_SKIP_CAUSE[self.kind].drops_constraint


@dataclass
class _ElectricConstraintSkip:
    """One electric constraint left out: no term the case can carry
    (*termless*), no limit (*unbounded*), a *term* the case cannot carry, for
    *reason* (*unsupported*), or a term outside the case whose cause leaves
    the constraint out (*outside*, reported by its :class:`_ElectricTermSkip`)."""

    constraint_code: int
    kind: Literal["termless", "unbounded", "unsupported", "outside"]
    term: str | None = None
    reason: str | None = None


@dataclass
class _AgrintTermSkip:
    """One AGRINT group term dropped for lack of a matching interchange line."""

    group_id: int
    sys_a: int
    sys_b: int


@dataclass
class _AgrintGroupSkip:
    """One AGRINT group dropped entirely (no valid terms after line lookup)."""

    group_id: int


class VminopResult(NamedTuple):
    """Result of :func:`convert_vminop_constraints`.

    ``constraints_dict`` is the full ``{"$schema", "constraints": [...]}``
    object; ``bounds`` is the full 5-column interval bounds table (``block_id`` always
    null — VminOP is stage-level, never per-block). ``per_stage_parameters``
    maps each ``pct_vminop_ree{code}`` name the expressions reference to its
    per-stage curve fraction (one value per study stage, ``0.0`` where the REE
    has no curve), for ``build_scalar_parameters``.
    """

    constraints_dict: dict
    bounds: pa.Table
    referenced_hydro_ids: list[int]
    per_stage_parameters: dict[str, list[float]]


class _VminopRees(NamedTuple):
    """Per-REE inputs of the VminOP constraints, keyed by REE code."""

    plants: dict[int, list[int]]
    shares: dict[int, list[StoredEnergyShare]]
    penalties: dict[int, float]
    names: dict[int, str]


def vminop_pct_name(ree_code: int) -> str:
    """Canonical ``@name`` for the per-stage security-curve fraction of one REE."""
    return f"pct_vminop_ree{ree_code}"


def _vminop_ree_shares(
    cadastro: pd.DataFrame,
    id_map: NewaveIdMap,
    acc_prod: dict[int, float],
    hydro_to_ree: dict[int, int],
) -> dict[int, list[StoredEnergyShare]]:
    """Every REE's VminOP shares, by REE code in plant-code order.

    Each reservoir counts its whole cascade in its own REE, as the source
    model's stored energy does, including the plants below a cut into another
    REE. ``hydros.json`` links the cut plant to the real plant below its
    fictitious twin, so novomodelo's accumulated productivity already spans that
    cascade. Never split it at the REE boundary the way DECOMP's RHE does for
    a reservoir with an ``EZ`` record
    (:func:`~novomodelo_bridge.decomp.converters.rhe_shares.build_rhe_shares`): that moves
    stored energy between REEs, so water held upstream in one REE meets
    another REE's curve.
    """
    shares: dict[int, list[StoredEnergyShare]] = defaultdict(list)
    for code, ree_code in sorted(hydro_to_ree.items()):
        # Gate on the source model's stored-energy plant set, not on
        # ``acc_prod > 0`` alone: run-of-river and special-regime plants such as
        # ITAIPU and JIRAU carry a positive accumulated productivity from
        # downstream powerhouses yet store no energy in the source model.
        if not _is_stored_energy_reservoir(cadastro, code):
            continue
        if acc_prod.get(code, 0.0) <= 0.0:
            continue
        try:
            hid = id_map.hydro_id(code)
        except KeyError:
            continue
        shares[ree_code].append(cascade_share(hid))
    return shares


def _build_hydro_to_ree(
    confhd_df: pd.DataFrame, *, fictitious: AbstractSet[int]
) -> dict[int, int]:
    """Return {plant_code: ree_code} for existing non-fictitious plants."""
    non_fict = active_hydros(confhd_df, fictitious=fictitious)
    return {int(r["codigo_usina"]): int(r["ree"]) for _, r in non_fict.iterrows()}


def compute_accumulated_integrated_productivities(
    cadastro: pd.DataFrame,
    confhd_df: pd.DataFrame,
    *,
    fictitious: AbstractSet[int],
) -> dict[int, float]:
    """Cascade-sum of per-plant stored-energy (EARM) productivity.

    Public, stable seam: the results comparator
    (:mod:`novomodelo_bridge.comparators.newave.results`) calls this to build its
    productivity-detail tab, so the ``(cadastro, confhd_df) -> {code: rho}``
    contract is shared across the converter↔comparator boundary. It is *not*
    interchangeable with :func:`compute_accumulated_productivities` (which uses
    the gen=ρ·Q point value); keep both distinct.

    Companion to :func:`compute_accumulated_productivities` but uses the
    EARM-flavored ρ that matches pmo.dat's
    ``produtibilidade_equivalente_volmin_volmax`` — the volmin→volmax integral
    for monthly reservoirs and the point at ``volume_referencia`` for
    run-of-river / special plants (see :func:`stored_energy_productivity`) —
    instead of the gen=ρ·Q point value at v_65.  Returns the cascade-summed
    values keyed by plant code.  Used as the base-case static check in
    :func:`convert_vminop_constraints` — the per-stage version is computed
    separately and accounts for CFUGA/CMONT overrides.

    Parameters
    ----------
    cadastro:
        The ``Hidr.cadastro`` DataFrame (with MODIF.DAT overrides applied).
    confhd_df:
        The ``Confhd.usinas`` DataFrame.
    fictitious:
        The case's fictitious plant codes (``NewaveCase.fictitious_codes``).
    """
    from novomodelo_bridge.newave.converters.fict_cascade import resolve_cascade

    resolutions = resolve_cascade(confhd_df, cadastro, fictitious=fictitious)
    downstream_map: dict[int, int | None] = {
        code: r.downstream_code for code, r in resolutions.items()
    }

    own_prod: dict[int, float] = {}
    for code, resolution in resolutions.items():
        if code in cadastro.index:
            own_prod[code] = stored_energy_productivity(cadastro.loc[code])
        else:
            own_prod[code] = 0.0
        own_prod[code] += resolution.fict_rho_sum

    return _cascade_sum(downstream_map, own_prod)


def compute_accumulated_productivities(
    cadastro: pd.DataFrame,
    confhd_df: pd.DataFrame,
    *,
    fictitious: AbstractSet[int],
) -> dict[int, float]:
    """Compute accumulated cascade productivity for each hydro plant.

    The accumulated productivity of a plant is its own productivity plus the
    accumulated productivity of its downstream plant.  This is computed by
    traversing the cascade DAG from downstream (sea-level sinks) to upstream.

    The cascade chain is resolved with
    :func:`novomodelo_bridge.newave.converters.fict_cascade.resolve_cascade`, so any
    fictitious plants between a real plant and its next real downstream are
    collapsed: the FICTs' ρ_eq is folded into the upstream real plant's own
    ρ_eq and the next real plant becomes the direct downstream.  This makes
    novomodelo-bridge's accumulated productivity reproduce the source model's
    ``produtibilidade_acumulada_calculo_earm`` from ``pmo.dat``.

    Parameters
    ----------
    cadastro:
        The ``Hidr.cadastro`` DataFrame (with MODIF.DAT overrides applied).
    confhd_df:
        The ``Confhd.usinas`` DataFrame.
    fictitious:
        The case's fictitious plant codes (``NewaveCase.fictitious_codes``).

    Returns
    -------
    dict[int, float]
        Mapping from plant code to accumulated productivity in MW/(m³/s).
    """
    from novomodelo_bridge.newave.converters.fict_cascade import resolve_cascade

    resolutions = resolve_cascade(confhd_df, cadastro, fictitious=fictitious)
    downstream_map: dict[int, int | None] = {
        code: r.downstream_code for code, r in resolutions.items()
    }

    own_prod: dict[int, float] = {}
    for code, resolution in resolutions.items():
        if code in cadastro.index:
            own_prod[code] = compute_productivity(cadastro.loc[code])
        else:
            own_prod[code] = 0.0
        own_prod[code] += resolution.fict_rho_sum

    return _cascade_sum(downstream_map, own_prod)


def _cascade_sum(
    downstream_map: dict[int, int | None],
    own_value: dict[int, float],
) -> dict[int, float]:
    """Topological cascade sum: result[h] = own_value[h] + result[downstream(h)].

    Plants with no downstream (sea sinks) keep their own value. Shared by the
    accumulated-productivity helpers of this module.

    Raises
    ------
    BridgeError
        If a cycle is detected in the downstream map.
    """
    result: dict[int, float] = {}

    def _accumulate(code: int, path: tuple[int, ...]) -> float:
        if code in path:
            cycle = path[path.index(code) :] + (code,)
            cycle_path = " → ".join(str(c) for c in cycle)
            raise BridgeError(
                f"Cascade cycle detected: {cycle_path}. This usually indicates "
                "a fictitious plant was removed that breaks the cascade topology."
            )
        if code in result:
            return result[code]
        ds = downstream_map.get(code)
        ds_acc = _accumulate(ds, (*path, code)) if ds is not None else 0.0
        result[code] = own_value.get(code, 0.0) + ds_acc
        return result[code]

    for code in downstream_map:
        _accumulate(code, ())
    return result


def compute_max_prodtacum_sin(case: NewaveCase) -> float:
    """Return ``MAX_PRODTACUM_SIN`` = max accumulated productivity at altura máxima.

    The source model converts the DESVIO ("outros usos da água" / water-withdrawal) and
    evaporation penalties with the **maximum accumulated cascade productivity** (manual
    §3.24). pmo.dat shows these penalties are **fixed** over the whole study — the max
    is ITAIPU's cascade, which carries no CFUGA/CMONT temporal override, so it never
    moves — and the per-plant productivity is taken at the **maximum height** (vol_max
    for monthly "M" reservoirs, ``volume_referencia`` for daily "D" and weekly "S"
    plants), i.e. the source model's
    ``produtibilidade_acumulada_calculo_altura_maxima``. On the example case this
    returns ≈ 6.4420, pmo's value.

    Returns 1.0 for a case without hydro plants, as
    :func:`hydro.compute_prodt_sin_mean` does.
    """
    from novomodelo_bridge.newave.converters.fict_cascade import resolve_cascade

    cadastro = _apply_permanent_overrides(case.hidr.cadastro, case)
    resolutions = resolve_cascade(
        case.hydro_plants, cadastro, fictitious=case.fictitious_codes
    )
    downstream_map: dict[int, int | None] = {
        code: r.downstream_code for code, r in resolutions.items()
    }
    own_max: dict[int, float] = {}
    for code, resolution in resolutions.items():
        if code in cadastro.index:
            hreg = cadastro.loc[code]
            if str(hreg["tipo_regulacao"]).strip() == "M":
                useful = float(hreg["volume_maximo"]) - float(hreg["volume_minimo"])
                own_max[code] = compute_productivity(
                    hreg, useful_volume_override=useful
                )
            else:
                own_max[code] = compute_productivity(hreg)
        else:
            own_max[code] = 0.0
        own_max[code] += resolution.fict_rho_sum

    acc = _cascade_sum(downstream_map, own_max)
    return max(acc.values(), default=1.0)


#: curva.dat ``TIPO DE PENALIZACAO`` values, as the file's own header names them.
_PENALIZATION_TYPES = {0: "FIXA", 1: "MAXPEN"}


def _warn_if_non_fixa_penalization(configuracoes_penalizacao: list[Any] | None) -> bool:
    """Warn when curva.dat selects a *non-FIXA* security-curve penalization.

    The penalization-config line of curva.dat carries, as its first field, the ``TIPO DE
    PENALIZACAO``: ``0`` = **FIXA** (a fixed per-violation penalty at the curve cost),
    ``1`` = **MAXPEN**.

    Novomodelo-bridge models the **FIXA** convention: a per-stage VminOP (minimum stored
    energy) slack penalized at the fixed curve cost.  This is the faithful equivalent of
    the source model FIXA, so a FIXA deck needs no warning.  It does **not** reproduce
    any other penalization, so such a deck will show an expected VminOP
    violation-penalty difference.

    Emits an INFO confirmation for FIXA and a WARNING for non-FIXA.  Returns
    ``True`` only when the (non-FIXA) warning fired (for testability).
    """
    if not configuracoes_penalizacao:
        return False
    try:
        tipo = int(configuracoes_penalizacao[0])
    except (TypeError, ValueError, IndexError):
        return False
    if tipo == 0:
        emit(
            Diagnostic(
                code="vminop-penalization-fixa",
                severity=Severity.INFO,
                category=_CATEGORY,
                title="Security curve penalized as in NEWAVE (FIXA)",
                summary=(
                    "curva.dat sets TIPO DE PENALIZACAO = 0 (FIXA), which matches "
                    "the converted case: each stage's shortfall below the "
                    "security curve is penalized at the curve cost."
                ),
            ),
            logger=_LOG,
        )
        return False
    label = _PENALIZATION_TYPES.get(tipo, f"type {tipo}")
    emit(
        Diagnostic(
            code="vminop-penalization-not-fixa",
            severity=Severity.WARNING,
            category=_CATEGORY,
            title=f"Security curve penalized as FIXA, not {label}",
            summary=(
                f"curva.dat sets TIPO DE PENALIZACAO = {tipo} ({label}), but the "
                "converted case penalizes each stage's shortfall below the "
                "security curve at the curve cost, NEWAVE's FIXA rule. The "
                "security-curve penalties, and the storage kept above the "
                "curve, can differ from NEWAVE's."
            ),
        ),
        logger=_LOG,
    )
    return True


def _curve_seasonalizes(configuracoes_penalizacao: list[Any] | None) -> bool:
    """Return whether the security curve is seasonalized in the post-study period.

    The penalization-config line of ``curva.dat`` carries, as its **third** field,
    the post-study (``Período Estático Final``) seasonalization flag for the
    security curve: ``1`` repeats the last study year's monthly curve across the
    static final period, anything else freezes December's value across the tail (the
    source model manual table, p.32-33). Returns ``False`` (freeze — the manual default)
    when the field is absent or unparseable.
    """
    if configuracoes_penalizacao is None:
        return False
    try:
        return int(configuracoes_penalizacao[2]) == 1
    except (TypeError, ValueError, IndexError):
        return False


def _is_stored_energy_reservoir(cadastro: pd.DataFrame, code: int) -> bool:
    """True iff the source model counts plant ``code``'s storage in a REE's stored
    energy.

    The source model's stored-energy (EARM) and VminOP accounting include **only
    monthly-regulating reservoirs** (``tipo_regulacao == "M"``) that have usable storage
    (``volume_maximo > volume_minimo``).  Run-of-river (``"D"``) and special-regime
    (``"S"``) plants are excluded even when their *accumulated* cascade productivity is
    positive from downstream powerhouses — e.g. ITAIPU (``"S"``) and JIRAU (``"D"``)
    carry storage but are not part of the source model's stored energy.  This reproduces
    the plant set of pmo.dat's ``produtibilidade_acumulada_calculo_earm`` column.

    Narrower than a plain useful-volume test (``volume_maximo > volume_minimo``
    alone): that broader criterion does not gate on ``tipo_regulacao``.
    """
    if code not in cadastro.index:
        return False
    if str(cadastro.loc[code, "tipo_regulacao"]).strip() != "M":
        return False
    vol_min = float(cadastro.loc[code, "volume_minimo"])
    vol_max = float(cadastro.loc[code, "volume_maximo"])
    return vol_max - vol_min > 0.0


def convert_vminop_constraints(
    case: NewaveCase,
    id_map: NewaveIdMap,
    allocator: ConstraintIdAllocator | None = None,
) -> VminopResult | None:
    """Convert curva.dat VminOP constraints to Novomodelo generic constraints.

    Each REE yields one constraint, bounded on every stage with a curve value::

        Σ @rho_acum_mwh_h{id} * hydro_useful_volume_final(id)
            >= @pct_vminop_ree{code} * (Σ @earm_max_mwh_h{id})

    i.e. useful stored energy (MWh) at least the curve fraction of the maximum
    useful stored energy. The coefficients are novomodelo's *integrated*
    accumulated productivity in MWh/hm³ — the source model's stored-energy
    (EARM) convention, not the gen = ρ·Q point ρ_acum. novomodelo moves the
    dead-volume term of ``hydro_useful_volume_final`` onto the bound, so the
    row matches the source model's ``pct·useful + dead`` bound on the absolute
    storage. The slack is ``per_unit``: the curve penalty is a price per MWh
    of violation on every stage, whatever its hours.

    Only monthly-regulating reservoirs with usable storage participate in a REE's
    expression (see :func:`_is_stored_energy_reservoir`); run-of-river and
    special-regime plants are excluded to match the source model's EARM plant set.
    Each reservoir counts its whole cascade in its own REE (see
    :func:`_vminop_ree_shares`).

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID mapping.
    allocator:
        Shared id source; defaults to a fresh :class:`ConstraintIdAllocator`
        (ids from 0) when omitted. The pipeline threads one instance across
        every emitter so ids stay contiguous across VminOP/electric/AGRINT.

    Returns
    -------
    VminopResult | None
        The constraints, their bounds, the referenced hydro ids and the
        per-stage ``pct_vminop_ree{code}`` parameters, or ``None`` when no
        VminOP constraint is emitted.
    """
    if case.curva is None:
        _LOG.debug("curva.dat not found; skipping VminOP constraints.")
        return None

    # Honor dger.dat's `curva_aversao` switch: The source model itself disables the
    # risk-aversion curve when this flag is 0, even if curva.dat is on disk. Mirror that
    # here so the converted novomodelo case matches the source model's behavior. When the
    # field is absent (None), preserve historical behavior and emit the constraints —
    # only an explicit 0 disables them.
    dger = case.dger
    if dger.curva_aversao == 0:
        _LOG.info(
            "dger.dat curva_aversao=0; NEWAVE disables the risk-aversion"
            " curve, so skipping VminOP constraints."
        )
        return None

    curva = case.curva
    curva_df = curva.curva_seguranca
    if curva_df is None or curva_df.empty:
        return None

    rees = _read_vminop_rees(case, id_map, curva.custos_penalidades)
    _require_declared_rees(curva_df, rees.names)

    # Novomodelo's per-stage curve slack reproduces the source model's FIXA penalization
    # (TIPO DE PENALIZACAO = 0); warn only when the deck selects a non-FIXA mode, which
    # the bridge does not reproduce.
    _warn_if_non_fixa_penalization(curva.configuracoes_penalizacao)

    # curva.dat's penalization line carries, as its third field, the post-study
    # seasonalization flag for the security curve (the "Período Estático Final"
    # rule, manual p.32-33). When set, the static final period repeats the last
    # study year's monthly curve; otherwise it freezes December's value across the
    # whole tail. Default (parse failure / absent) is freeze, matching the manual.
    seasonalize_curve_post_study = _curve_seasonalizes(curva.configuracoes_penalizacao)

    allocator = allocator or ConstraintIdAllocator()
    builder = GenericConstraintBuilder(allocator)
    per_stage_parameters, all_referenced_ids = _add_vminop_constraints(
        builder,
        curva_df,
        rees,
        case.horizon,
        seasonalize=seasonalize_curve_post_study,
    )

    result = builder.result()
    if result is None:
        return None

    constraints_dict = {
        "$schema": novomodelo_schemas.schema_url_for(
            "constraints/generic_constraints.json"
        ),
        "constraints": result.constraints,
    }

    _LOG.info(
        "Generated %d VminOP constraints with %d stage bounds.",
        len(result.constraints),
        result.bounds.num_rows,
    )

    return VminopResult(
        constraints_dict,
        result.bounds,
        sorted(all_referenced_ids),
        per_stage_parameters,
    )


def _require_declared_rees(curva_df: pd.DataFrame, ree_names: dict[int, str]) -> None:
    """Fail when the security curve names a REE that ree.dat does not declare.

    Every curve block belongs to a deck REE, so an undeclared code means
    curva.dat was misread; converting on would silently drop those REEs'
    VminOP constraints.
    """
    unknown = sorted(
        {int(code) for code in curva_df["codigo_ree"].unique()} - set(ree_names)
    )
    if not unknown:
        return
    label = "REE" if len(unknown) == 1 else "REEs"
    codes = ", ".join(str(code) for code in unknown)
    raise FieldParseError(
        f"curva.dat: the security curve names {label} {codes}, which ree.dat "
        "does not declare. The file was misread, or it names a REE the deck "
        "does not have; converting it would drop the security-curve (VminOP) "
        "constraints.",
        path="curva.dat",
        field="CURVA DE SEGURANCA",
    )


def _read_vminop_rees(
    case: NewaveCase, id_map: NewaveIdMap, penalty_df: pd.DataFrame | None
) -> _VminopRees:
    """Each REE's plants, VminOP shares, curva.dat penalty and ree.dat name."""
    hidr = case.hidr
    ree_file = case.ree

    cadastro = _apply_permanent_overrides(hidr.cadastro, case)
    confhd_df = case.hydro_plants

    # Plants with no positive integrated cascade productivity store no energy.
    fictitious = case.fictitious_codes
    acc_prod = compute_accumulated_integrated_productivities(
        cadastro, confhd_df, fictitious=fictitious
    )

    hydro_to_ree = _build_hydro_to_ree(confhd_df, fictitious=fictitious)
    shares = _vminop_ree_shares(cadastro, id_map, acc_prod, hydro_to_ree)

    plants: dict[int, list[int]] = defaultdict(list)
    for code, ree_code in hydro_to_ree.items():
        plants[ree_code].append(code)

    penalties: dict[int, float] = {}
    if penalty_df is not None and not penalty_df.empty:
        for _, row in penalty_df.iterrows():
            penalties[int(row["codigo_ree"])] = float(row["penalidade"])

    names: dict[int, str] = {}
    ree_df = ree_file.rees
    if ree_df is not None:
        for _, row in ree_df.iterrows():
            names[int(row["codigo"])] = str(row["nome"]).strip()

    return _VminopRees(plants, shares, penalties, names)


def _add_vminop_constraints(
    builder: GenericConstraintBuilder,
    curva_df: pd.DataFrame,
    rees: _VminopRees,
    horizon: StudyHorizon,
    *,
    seasonalize: bool,
) -> tuple[dict[str, list[float]], set[int]]:
    """Add one VminOP constraint per curva.dat REE that can carry one.

    Returns the ``pct_vminop_ree{code}`` per-stage parameters and the hydro ids
    the added expressions reference.
    """
    per_stage_parameters: dict[str, list[float]] = {}
    all_referenced_ids: set[int] = set()

    # Loop-accumulate-then-emit-once: one record per skipped/clamped REE,
    # emitted after the loop so the per-REE detail survives finalize_diagnostics'
    # (code, summary) de-dup (see converters/thermal.py's _GtminRecord idiom).
    vminop_skips: list[_VminopSkip] = []
    penalty_clamps: list[_VminopPenaltyClamp] = []

    for ree_code in sorted(curva_df["codigo_ree"].unique()):
        ree_code = int(ree_code)
        hydros_in_ree = rees.plants.get(ree_code, [])

        if not hydros_in_ree:
            vminop_skips.append(
                _VminopSkip(
                    ree_code=ree_code,
                    ree_name=rees.names[ree_code],
                    reason="no hydro plant",
                )
            )
            continue

        shares = rees.shares.get(ree_code, [])
        if not shares:
            vminop_skips.append(
                _VminopSkip(
                    ree_code=ree_code,
                    ree_name=rees.names[ree_code],
                    reason="no plant stores energy",
                )
            )
            continue

        pct_name = vminop_pct_name(ree_code)
        expression = stored_energy_floor([(1.0, s) for s in shares], pct_name)
        # Every hydro an ``@…_h{id}`` parameter names must be declared.
        referenced_ids = [int(h) for h in re.findall(r"@\w+?_h(\d+)\b", expression)]
        ree_name = rees.names[ree_code]
        penalty = rees.penalties.get(ree_code, _VMINOP_DEFAULT_PENALTY)
        if penalty <= 0.0:
            penalty_clamps.append(
                _VminopPenaltyClamp(
                    ree_code=ree_code,
                    ree_name=ree_name,
                    declared=penalty,
                    applied=_VMINOP_DEFAULT_PENALTY,
                )
            )
            penalty = _VMINOP_DEFAULT_PENALTY

        ree_curva = curva_df[curva_df["codigo_ree"] == ree_code].sort_values("data")
        pct_by_stage = _vminop_pct_by_stage(ree_curva, horizon, seasonalize=seasonalize)
        if not pct_by_stage:
            continue

        builder.add(
            name=f"VminOP_{ree_name}",
            description=f"Minimum stored energy for REE {ree_code} ({ree_name})",
            expression=expression,
            slack=soft_slack(penalty, "per_unit"),
            slots=[(stage_id, None, 0.0, None) for stage_id in sorted(pct_by_stage)],
        )
        per_stage_parameters[pct_name] = [
            pct_by_stage.get(stage_id, 0.0) / 100.0
            for stage_id in range(horizon.total_stages)
        ]
        all_referenced_ids.update(referenced_ids)

    _emit_vminop_skips(vminop_skips)
    _emit_vminop_penalty_clamps(penalty_clamps)
    return per_stage_parameters, all_referenced_ids


def _vminop_pct_by_stage(
    ree_curva: pd.DataFrame, horizon: StudyHorizon, *, seasonalize: bool
) -> dict[int, float]:
    """One REE's security-curve percentage on each stage it binds, by stage id.

    A horizon that differs from the deck's ignores the rows dated at or after its
    cutoff: a shortened study's post-study repeats or freezes the study's own
    stages, and added post-study months read no row dated past the deck's horizon
    end.
    """
    # Curve percentage per stage. curva.dat only covers the study period.
    # Extend into the post-study ("Período Estático Final") per source-model's
    # rule (manual table p.32-33): seasonalize (repeat the last study year's
    # monthly curve) when curva.dat's third penalization field is set,
    # otherwise freeze December's value across the whole tail.
    start_year = horizon.start_year
    start_month = horizon.start_month
    num_stages = horizon.total_stages
    study_months = horizon.study_months

    seasonal_pct: dict[int, float] = {}  # calendar_month -> last percentage
    pct_by_stage: dict[int, float] = {}
    for _, crow in ree_curva.iterrows():
        dt: datetime = crow["data"]
        stage_id = (dt.year - start_year) * 12 + (dt.month - start_month)
        if stage_id < 0 or stage_id >= num_stages or horizon.after_cutoff(stage_id):
            continue
        percentage = float(crow["valor"])
        seasonal_pct[dt.month] = percentage  # last value wins
        pct_by_stage[stage_id] = percentage

    # In-study gaps (and the post-study tail when seasonalized) use the
    # seasonal pattern; otherwise the tail freezes at the last in-study
    # stage's percentage (December of the last study year, forward-filled if
    # that exact stage had no explicit row).
    if seasonal_pct:
        in_study = [s for s in pct_by_stage if s < study_months]
        freeze_pct = pct_by_stage[max(in_study)] if in_study else None
        for stage_id in range(num_stages):
            if stage_id in pct_by_stage:
                continue
            if stage_id >= study_months and not seasonalize:
                pct = freeze_pct
            else:
                cal_month = ((start_month - 1 + stage_id) % 12) + 1
                pct = seasonal_pct.get(cal_month)
            if pct is not None:
                pct_by_stage[stage_id] = pct

    return pct_by_stage


def _emit_vminop_skips(skips: list[_VminopSkip]) -> None:
    """Emit the ``vminop-ree-not-expressible`` note, one row per skipped REE."""
    if not skips:
        return
    emit(
        Diagnostic(
            code="vminop-ree-not-expressible",
            severity=Severity.INFO,
            category=_CATEGORY,
            title=f"Security curve of REEs without storage not converted ({len(skips)})",
            summary=(
                "The listed REEs with a curva.dat security curve have no "
                "plant that stores energy, so the curve's floor is zero and the "
                "conversion writes no constraint for them."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Reason"],
                rows=[[s.ree_code, s.ree_name, s.reason] for s in skips],
                justify=["right", "left", "left"],
            ),
        ),
        logger=_LOG,
    )


def _emit_vminop_penalty_clamps(clamps: list[_VminopPenaltyClamp]) -> None:
    """Emit the ``vminop-penalty-nonpositive`` WARNING, one row per clamped REE."""
    if not clamps:
        return
    emit(
        Diagnostic(
            code="vminop-penalty-nonpositive",
            severity=Severity.WARNING,
            category=_CATEGORY,
            title=f"Security-curve penalties not positive ({len(clamps)})",
            summary=(
                "The listed REEs give curva.dat a security-curve penalty "
                "that is not positive, so the conversion penalizes their "
                f"shortfall at {_VMINOP_DEFAULT_PENALTY:g} instead."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Declared penalty", "Applied penalty"],
                rows=[[c.ree_code, c.ree_name, c.declared, c.applied] for c in clamps],
                justify=["right", "left", "right", "right"],
            ),
            remediation="Give the listed REEs a positive penalty in curva.dat.",
        ),
        logger=_LOG,
    )


# ---------------------------------------------------------------------------
# Electric constraints from restricao-eletrica.csv
# ---------------------------------------------------------------------------

_UNBOUNDED_THRESHOLD = -1.0e29  # values below this are treated as -inf

_YearMonth = tuple[int, int]

_ELECTRIC_FIELD_LABELS = {
    "codigo_restricao": "constraint code",
    "formula": "formula",
    "data_inicio": "start period (YYYY/MM)",
    "data_fim": "end period (YYYY/MM)",
    "patamar": "load block",
}


class _ElectricLimit(NamedTuple):
    """One ``RE-LIM-FORM-PER-PAT`` or ``RHQ-LIM-FORM-PER-PAT`` row; a ``None``
    limit is unbounded."""

    first: _YearMonth
    last: _YearMonth
    block: int  # 1-based patamar
    lower: float | None
    upper: float | None


def has_electric_records(restricoes: Restricoes) -> bool:
    """Whether restricao-eletrica.csv holds a record
    :func:`convert_electric_constraints` reads: an ``RE``, ``RE-HORIZ-PER``
    or ``RE-LIM-FORM-PER-PAT`` line."""
    return any(
        not frame.empty
        for frame in (
            restricoes.re(df=True),
            restricoes.re_horiz_per(df=True),
            restricoes.re_lim_form_per(df=True),
        )
    )


def _read_restricao_eletrica(
    restricoes: Restricoes, path: Path
) -> tuple[
    dict[int, str],
    dict[int, tuple[_YearMonth, _YearMonth]],
    dict[int, list[_ElectricLimit]],
]:
    """restricao-eletrica.csv's formulas (``RE``), horizons (``RE-HORIZ-PER``)
    and limits (``RE-LIM-FORM-PER-PAT``), by constraint code.

    Raises:
        SourceFileError: a record lacks a field the conversion needs.
        UnsupportedSourceError: a limit is an expression, such as the
            manual's conditional ``se(...)`` limits.
        FieldParseError: a limit is neither a number nor an expression.
    """
    expressions = {
        as_int(row["codigo_restricao"]): str(row["formula"])
        for row in _electric_rows(
            restricoes.re(df=True), "RE", ("codigo_restricao", "formula"), path
        )
    }
    horizons = {
        as_int(row["codigo_restricao"]): (
            _year_month(row["data_inicio"]),
            _year_month(row["data_fim"]),
        )
        for row in _electric_rows(
            restricoes.re_horiz_per(df=True),
            "RE-HORIZ-PER",
            ("codigo_restricao", "data_inicio", "data_fim"),
            path,
        )
    }
    limits: dict[int, list[_ElectricLimit]] = defaultdict(list)
    for row in _electric_rows(
        restricoes.re_lim_form_per(df=True),
        "RE-LIM-FORM-PER-PAT",
        ("codigo_restricao", "data_inicio", "data_fim", "patamar"),
        path,
    ):
        cod = as_int(row["codigo_restricao"])
        limits[cod].append(
            _ElectricLimit(
                first=_year_month(row["data_inicio"]),
                last=_year_month(row["data_fim"]),
                block=as_int(row["patamar"]),
                lower=_electric_limit(row["limite_inferior"], cod, path),
                upper=_electric_limit(row["limite_superior"], cod, path),
            )
        )
    return expressions, horizons, dict(limits)


def _electric_rows(
    frame: pd.DataFrame,
    record: str,
    required: tuple[str, ...],
    path: Path,
) -> list[dict[str, object]]:
    """*frame*'s rows, as read by inewave's ``df=True`` accessor of *record*.

    Raises:
        SourceFileError: a row lacks one of the *required* columns; the reader
            reads a missing or unreadable field as ``None``.
    """
    if frame.empty:
        return []
    rows: list[dict[str, object]] = frame.to_dict("records")
    for row in rows:
        missing = [_ELECTRIC_FIELD_LABELS[col] for col in required if is_na(row[col])]
        if missing:
            raise SourceFileError(
                f"{path.name} has a {record} line without a readable "
                f"{', '.join(missing)}",
                path=str(path),
                field=record,
            )
    return rows


def _year_month(value: object) -> _YearMonth:
    stamp = as_timestamp(value)
    return stamp.year, stamp.month


def _electric_limit(value: object, cod: int, path: Path) -> float | None:
    """A ``RE-LIM-FORM-PER-PAT`` limit, ``None`` when unbounded: a blank field
    (manual §3.45.2) or a value at or below ``_UNBOUNDED_THRESHOLD``.

    Raises:
        UnsupportedSourceError: the limit is an expression, not a number.
        FieldParseError: the limit is neither a number nor an expression.
    """
    if is_na(value) or not str(value).strip():
        return None
    text = str(value).strip()
    try:
        limit = float(text)
    except ValueError:
        pass
    else:
        return None if limit <= _UNBOUNDED_THRESHOLD else limit
    where = f"{path.name}: constraint {cod} has the RE-LIM-FORM-PER-PAT limit {text!r}"
    try:
        parse_expression(text)
    except MalformedElectricalExpression as err:
        raise FieldParseError(
            f"{where}, which is neither a number nor an electrical expression: {err}",
            path=str(path),
            field="RE-LIM-FORM-PER-PAT",
        ) from err
    raise UnsupportedSourceError(
        f"{where}; a limit written as an expression, such as a conditional "
        "se(...) limit, is not converted yet",
        path=str(path),
        field="RE-LIM-FORM-PER-PAT",
    )


#: Why the case cannot carry a restricao-eletrica.csv formula term, keyed as
#: :attr:`EntityTables.not_converted` is. A constraint with one is left out
#: whole: without the term its sum is not the source model's.
_NOT_CONVERTED = {
    "ener_comerc": "the case has no commercial energy variable",
    "ger_pee": "renewable parks are not converted",
    "ger_conjh": "the case has no unit-group generation variable",
    "disp_usih": "the case has no available-power variable",
    "carga_ande": "the ANDE load is not converted",
    PEQ_PREFIX: "small-plant series are not converted",
}

#: The kind of each formula term outside the case, by its cause and what the
#: case lacks.
_FORMULA_TERM_SKIPS: dict[tuple[OutsideTerm, str], _TermSkipKind] = {
    (OutsideTerm.NOT_GENERATING, ENTITY_KINDS["hydros"]): "hydro-idle",
    (OutsideTerm.ABSENT, ENTITY_KINDS["hydros"]): "hydro-unmapped",
    (OutsideTerm.ABSENT, ENTITY_KINDS["thermals"]): "thermal-unmapped",
    (OutsideTerm.NO_LINE, "line"): "no-line",
}

_UNDECLARED_SUBSYSTEM = "names a subsystem sistema.dat does not declare"


def _entity_tables(
    id_map: NewaveIdMap,
    line_id_map: Mapping[tuple[int, int], int],
    idle_hydros: AbstractSet[int],
) -> EntityTables:
    """The ids a translated formula cites; *idle_hydros* are the confhd.dat
    plants the case leaves out as generating nothing."""
    buses = {code: id_map.bus_id(code) for code in id_map.all_bus_ids}
    return EntityTables(
        code_map={
            "hydros": {code: id_map.hydro_id(code) for code in id_map.all_hydro_codes},
            "thermals": {
                code: id_map.thermal_id(code) for code in id_map.all_thermal_codes
            },
            "submarkets": buses,
        },
        machine_sets={},
        contract_kinds={},
        lines=frozenset((buses[low], buses[high]) for low, high in line_id_map),
        idle={"hydros": frozenset(idle_hydros)},
        not_converted=_NOT_CONVERTED,
    )


@dataclass(frozen=True)
class _CsvScope:
    """restricao-eletrica.csv as the scope of its own formulas: it declares no
    named expression or data alias, an ``re(R)`` reads the formula of its
    constraint R as a named expression, and every data term is one the case
    cannot carry (:data:`_NOT_CONVERTED`), so no data node is asked for."""

    formulas: Mapping[int, str]

    def is_expression(self, name: str) -> bool:
        return False

    def is_alias(self, name: str) -> bool:
        return False

    def expression(self, name: str) -> Node:
        raise ValueError(f"restricao-eletrica.csv declares no expression {name!r}")

    def alias(self, name: str) -> Node:
        raise ValueError(f"restricao-eletrica.csv declares no alias {name!r}")

    def data(self, name: str) -> Node:
        raise ValueError(f"the case carries no value of the data term {name!r}")

    def reference(self, code: int, where: str) -> Node:
        """``@restriction_<code>_formula``.

        Raises
        ------
        MalformedElectricalExpression
            The file gives constraint *code* no formula.
        """
        if code not in self.formulas:
            raise MalformedElectricalExpression(
                f"{where}: constraint {code} has no formula in the file"
            )
        return Param(restriction_formula_name(code))

    def body(self, name: str) -> NamedText | None:
        code = self._codes.get(name)
        if code is None:
            return None
        return NamedText(self.formulas[code], f"constraint {code}")

    @cached_property
    def _codes(self) -> Mapping[str, int]:
        return {restriction_formula_name(code): code for code in self.formulas}


@dataclass(frozen=True)
class _Formulas:
    """restricao-eletrica.csv's formulas translated, by constraint code, and
    the constraints each one's ``re(R)`` calls read, in text order."""

    translations: Mapping[int, Translation]
    cited: Mapping[int, tuple[int, ...]]

    def expression_records(self, kept: Iterable[int]) -> list[dict]:
        """The ``expressions`` records of ``generic_constraints.json``: the
        formula of each constraint an ``re(R)`` of the *kept* constraints'
        formulas reads, directly or through others, by code."""
        reached: set[int] = set()
        pending = [code for root in kept for code in self.cited.get(root, ())]
        while pending:
            if (code := pending.pop()) not in reached:
                reached.add(code)
                pending.extend(self.cited.get(code, ()))
        return [
            {
                "name": restriction_formula_name(code),
                "expression": self.translations[code].text,
            }
            for code in sorted(reached)
        ]


def _translate_formulas(
    formulas: Mapping[int, str], tables: EntityTables, path: Path
) -> _Formulas:
    """Each restricao-eletrica.csv formula translated into the case's
    vocabulary and ids (:class:`Translator`), by constraint code.

    Raises:
        FieldParseError: a formula is malformed, as :class:`Translator`
            raises ``MalformedElectricalExpression``, or the formulas read
            each other in a cycle.
        UnsupportedSourceError: a formula holds a ``se`` novomodelo cannot
            select between.
    """
    translator = Translator(_CsvScope(formulas), tables)
    try:
        cited = {
            cod: _cited_constraints(cod, text, formulas)
            for cod, text in sorted(formulas.items())
        }
        reject_cycles(cited, cited, lambda code: f"constraint {code}")
        translations = {
            cod: translator.formula(text, context=f"constraint {cod}")
            for cod, text in sorted(formulas.items())
        }
    except MalformedElectricalExpression as err:
        raise FieldParseError(
            f"{path.name}: {err}", path=str(path), field="RE"
        ) from err
    except UnsupportedSourceError as err:
        raise UnsupportedSourceError(
            f"{path.name}: {err}", path=str(path), field="RE"
        ) from err
    return _Formulas(translations, cited)


def _cited_constraints(
    cod: int, text: str, formulas: Mapping[int, str]
) -> tuple[int, ...]:
    """The constraints with a formula that constraint *cod*'s formula *text*
    reads with ``re(R)``, in text order."""
    tree = parse_in_context(parse_expression, text, f"constraint {cod}")
    return tuple(
        code
        for node in iter_nodes(tree)
        if isinstance(node, Call)
        and node.name == "re"
        and (code := reference_code(node)) is not None
        and code in formulas
    )


def translate_flow_formulas(
    case: NewaveCase, id_map: NewaveIdMap
) -> dict[int, Translation]:
    """restricao-vazao.csv's ``RHQ`` formulas translated into the case's
    vocabulary and ids (:func:`translate_flow_formula`), by constraint code;
    empty when the deck has no such file.

    The ``RHQ-LS-LPP-VOLI`` lines are refused first, in restricao-vazao.csv and
    then in restricao-vazao-limites-lpp.csv, whichever of them holds the
    lines; the manual places them in the second.

    Raises:
        UnsupportedSourceError: a file holds ``RHQ-LS-LPP-VOLI`` lines, the LPP
            flow constraints.
        SourceFileError: a line lacks a field the conversion needs.
        FieldParseError: a formula is malformed, holds anything but numbers,
            signs and flow terms, or is not linear.
    """
    path, reader = case.files.restricao_vazao, case.restricao_vazao
    for file, source in (
        (path, reader),
        (case.files.restricao_vazao_limites_lpp, case.restricao_vazao_limites_lpp),
    ):
        if file is None or source is None:
            continue
        lines = _electric_rows(
            source.rhq_ls_lpp_voli(df=True),
            "RHQ-LS-LPP-VOLI",
            ("codigo_restricao",),
            file,
        )
        if lines:
            codes = sorted({as_int(row["codigo_restricao"]) for row in lines})
            raise UnsupportedSourceError(
                f"{file.name}: the LPP flow constraints "
                f"{', '.join(map(str, codes))} (RHQ-LS-LPP-VOLI) are not converted yet",
                path=str(file),
                field="RHQ-LS-LPP-VOLI",
            )
    if path is None or reader is None:
        return {}
    inputs = read_pumping_inputs(case)
    tables = EntityTables(
        code_map={
            "hydros": _entity_tables(id_map, {}, frozenset()).code_map["hydros"],
            "pumping_stations": {}
            if inputs is None
            else pumping_station_id_map(inputs),
        },
        machine_sets={},
        contract_kinds={},
        lines=frozenset(),
        idle={},
    )
    formulas = {
        as_int(row["codigo_restricao"]): str(row["formula"])
        for row in _electric_rows(
            reader.rhq(df=True), "RHQ", ("codigo_restricao", "formula"), path
        )
    }
    translations: dict[int, Translation] = {}
    for code, text in sorted(formulas.items()):
        try:
            translations[code] = translate_flow_formula(
                text, tables, context=f"{path.name}: RHQ {code} formula"
            )
        except MalformedElectricalExpression as err:
            raise FieldParseError(str(err), path=str(path), field="RHQ") from err
    return translations


class _ElectricExpression(NamedTuple):
    """One electric constraint's expression in the case's vocabulary, and the
    loads it writes as LP terms outside a condition
    (:attr:`~novomodelo_bridge.core.electrical_translate.Translation.load_terms`)."""

    text: str
    load_terms: tuple[str, ...] = ()


def _formula_expression(
    cod: int, translation: Translation, term_skips: list[_ElectricTermSkip]
) -> _ElectricExpression | _ElectricConstraintSkip:
    """Constraint ``cod``'s translated formula, or its skip: the first term the
    case cannot carry, else the first on a subsystem sistema.dat does not
    declare, leaves it out (*unsupported*); otherwise as
    :func:`_expression_or_skip`."""
    unsupported = [(term.term, term.reason) for term in translation.not_converted]
    unsupported += [
        (hit.term, _UNDECLARED_SUBSYSTEM)
        for hit in translation.outside
        if hit.missing == ENTITY_KINDS["submarkets"]
    ]
    if unsupported:
        term, reason = unsupported[0]
        return _ElectricConstraintSkip(cod, "unsupported", term, reason)
    return _expression_or_skip(
        cod,
        translation.text if translation.has_lp_term else None,
        [_formula_term_skip(cod, hit) for hit in translation.outside],
        term_skips,
        translation.load_terms,
    )


def _formula_term_skip(cod: int, hit: OutsideHit) -> _ElectricTermSkip:
    kind = _FORMULA_TERM_SKIPS[hit.cause, hit.missing]
    codes = _term_codes(hit.term)
    if kind == "no-line":
        sys_from, sys_to = codes
        return _ElectricTermSkip(
            cod, kind, "restricao-eletrica.csv", sys_from=sys_from, sys_to=sys_to
        )
    (plant_code,) = codes
    return _ElectricTermSkip(cod, kind, "restricao-eletrica.csv", plant_code=plant_code)


def _term_codes(term: str) -> tuple[int, ...]:
    """The entity codes of a term outside the case, as the source writes it."""
    call = parse_expression(term)
    if isinstance(call, Call):
        codes = [int(arg.text) for arg in call.args if isinstance(arg, Number)]
        if len(codes) == len(call.args):
            return tuple(codes)
    raise ValueError(f"{term!r} is not a term on entity codes")


def _expression_or_skip(
    cod: int,
    text: str | None,
    skips: list[_ElectricTermSkip],
    term_skips: list[_ElectricTermSkip],
    load_terms: tuple[str, ...] = (),
) -> _ElectricExpression | _ElectricConstraintSkip:
    """Constraint ``cod``'s expression *text*, or its skip: a term in *skips*
    whose cause drops the constraint leaves it out (*outside*), and so does
    no LP term, *text* ``None`` (*termless*).

    The skips the outcome reports move to *term_skips*: those that left the
    constraint out, or every one of a constraint kept.
    """
    outside = [skip for skip in skips if skip.drops_constraint]
    if outside:
        term_skips.extend(outside)
        return _ElectricConstraintSkip(cod, "outside")
    if text is None:
        return _ElectricConstraintSkip(cod, "termless")
    term_skips.extend(skips)
    return _ElectricExpression(text, load_terms)


def _directional_flow(
    line_id_map: dict[tuple[int, int], int], a: int, b: int
) -> str | None:
    """The source model's non-negative flow from subsystem *a* to *b* as a
    novomodelo line variable, or ``None`` when no line joins the pair."""
    line_id = line_id_map.get((min(a, b), max(a, b)))
    if line_id is None:
        return None
    # The direction is the variable choice, never a negated coefficient or a
    # signed ``line_exchange``: either lets the sum go negative when a term
    # flows in its non-canonical direction, diluting the bound.
    return f"line_direct({line_id})" if a < b else f"line_reverse({line_id})"


def _unmapped_hydro_kind(
    plant_code: int, idle_hydros: AbstractSet[int]
) -> _TermSkipKind:
    return "hydro-idle" if plant_code in idle_hydros else "hydro-unmapped"


def _stage_ids_between(
    first: tuple[int, int],
    last: tuple[int, int],
    *,
    start_year: int,
    start_month: int,
) -> Iterator[int]:
    """0-based stage id of every ``(year, month)`` from *first* through *last*.

    Months outside the horizon yield out-of-range ids; callers keep the stages
    they cover.
    """
    year, month = first
    while (year, month) <= last:
        yield (year - start_year) * 12 + (month - start_month)
        month += 1
        if month > 12:
            month = 1
            year += 1


# Sentinel stage index returned when the individualizado cutoff date is
# unavailable: a value past any realistic horizon, so every stage is treated
# as individualised (no cutoff applied).
_NO_INDIVIDUALIZADO_CUTOFF = 9999


_CUTOFF_EFFECT = (
    "The electric constraints take their restricao-eletrica.csv ceilings on "
    "every stage, without the re.dat ceilings NEWAVE applies after that period."
)


def _get_individualizado_cutoff(
    case: NewaveCase,
    start_year: int,
    start_month: int,
) -> int:
    """Return the first post-individualizado stage index.

    Reads REE.DAT for ``mes_fim_individualizado``/``ano_fim_individualizado``
    and converts to a 0-based stage index.  All REEs share the same cutoff
    date in production cases; we take the first REE's value.

    Returns the :data:`_NO_INDIVIDUALIZADO_CUTOFF` sentinel (a stage index
    beyond any real horizon) when the REE information is missing or unreadable.
    Because ``is_post_indiv = stage >= cutoff`` is then always False, the
    post-individualizado RE / seasonal-extrapolation bounds are dropped — so
    both fallback paths emit a structured diagnostic on the collect() sink
    rather than degrading silently.
    """
    try:
        ree_df = case.ree.rees
        if ree_df is None or ree_df.empty:
            emit(
                Diagnostic(
                    code="individualizado-cutoff-unknown",
                    severity=Severity.WARNING,
                    category=_CATEGORY,
                    title="End of the individualized period unknown",
                    summary=(
                        "ree.dat lists no REE, so the conversion cannot tell "
                        f"where the individualized period ends. {_CUTOFF_EFFECT}"
                    ),
                ),
                logger=_LOG,
            )
            return _NO_INDIVIDUALIZADO_CUTOFF
        row = ree_df.iloc[0]
        end_month = int(row["mes_fim_individualizado"])
        end_year = int(row["ano_fim_individualizado"])
        return (end_year - start_year) * 12 + (end_month - start_month)
    except (OSError, ValueError, KeyError) as exc:
        emit(
            Diagnostic(
                code="individualizado-cutoff-unknown",
                severity=Severity.WARNING,
                category=_CATEGORY,
                title="End of the individualized period unknown",
                summary=(
                    "The end of the individualized period could not be read "
                    f"from ree.dat. {_CUTOFF_EFFECT}"
                ),
                notes=[f"Reason: {exception_reason(exc)}"],
            ),
            logger=_LOG,
        )
        return _NO_INDIVIDUALIZADO_CUTOFF


def _parse_re_dat(
    case: NewaveCase,
    start_year: int,
    start_month: int,
    end_stage: int,
    num_patamares: int = 3,
) -> tuple[
    dict[int, list[int]],
    dict[int, dict[tuple[int, int], float]],
    dict[int, frozenset[int]],
]:
    """Parse RE.DAT into plant sets and per-stage upper bound maps.

    Returns
    -------
    conjuntos : dict[int, list[int]]
        Mapping from constraint code to list of the source model plant codes.
    re_dat_bounds : dict[int, dict[tuple[int, int], float]]
        ``{constraint_code: {(stage_id, block_id): upper_bound}}``.
        ``patamar=0`` in RE.DAT is expanded to all blocks.  A bound covers
        only the stages its own row declares, and only those before
        ``end_stage`` — the row's ``mes_fim``/``ano_fim`` ends it, and stages no
        row covers carry no bound.
    re_dat_reach : dict[int, frozenset[int]]
        ``{constraint_code: block_ids}``: the blocks whose bound at stage
        ``end_stage - 1`` comes from a row that continues past it.
    """
    conjuntos: dict[int, list[int]] = {}
    re_dat_bounds: dict[int, dict[tuple[int, int], float]] = {}
    re_dat_reach: dict[int, frozenset[int]] = {}

    try:
        re_file = case.re_dat
    except Exception as exc:
        emit(
            unreadable_file_diagnostic(
                code="re-dat-unreadable",
                file_name="re.dat",
                category=_CATEGORY,
                effect="the case has none of its generation limits on plant sets.",
                exc=exc,
            ),
            logger=_LOG,
        )
        return conjuntos, re_dat_bounds, re_dat_reach

    if re_file is None:
        return conjuntos, re_dat_bounds, re_dat_reach

    # Plant sets per constraint code.
    uc_df = re_file.usinas_conjuntos
    if uc_df is not None and not uc_df.empty:
        for _, row in uc_df.iterrows():
            code = int(row["conjunto"])
            plant = int(row["codigo_usina"])
            conjuntos.setdefault(code, []).append(plant)

    # Build per-constraint step-function bounds from restricoes.
    rest_df = re_file.restricoes
    if rest_df is None or rest_df.empty:
        return conjuntos, re_dat_bounds, re_dat_reach

    for group_key, grp in rest_df.groupby("conjunto"):
        code = as_int(group_key)
        # Collect changepoints: [(stage_id, patamar, value, row's last stage)]
        changepoints: list[tuple[int, int, float, int]] = []
        for _, row in grp.iterrows():
            mi = int(row["mes_inicio"])
            ai = int(row["ano_inicio"])
            mf = int(row["mes_fim"])
            af = int(row["ano_fim"])
            pat = int(row["patamar"])  # 0 = all blocks
            value = float(row["restricao"])
            last = (af - start_year) * 12 + (mf - start_month)

            # Expand date range into individual stages.
            for sid in _stage_ids_between(
                (ai, mi), (af, mf), start_year=start_year, start_month=start_month
            ):
                if 0 <= sid < end_stage:
                    changepoints.append((sid, pat, value, last))

        if not changepoints:
            continue

        # Patamar 0 sorts first, so a patamar-specific row wins its block.
        changepoints.sort()
        stage_bounds: dict[tuple[int, int], float] = {}
        last_at_end: dict[int, int] = {}

        for sid, pat, val, last in changepoints:
            blocks = range(num_patamares) if pat == 0 else (pat - 1,)
            for b in blocks:
                stage_bounds[(sid, b)] = val
                if sid == end_stage - 1:
                    last_at_end[b] = last

        re_dat_bounds[code] = stage_bounds
        re_dat_reach[code] = frozenset(
            b for b, last in last_at_end.items() if last >= end_stage
        )

    return conjuntos, re_dat_bounds, re_dat_reach


class ElectricConstraintResult(NamedTuple):
    """The electric constraints as generic constraints: the ``constraints``
    records of ``generic_constraints.json``, their bounds table and the
    ``expressions`` records their formulas read with ``re(R)``."""

    constraints: list[dict]
    bounds: pa.Table
    expressions: list[dict]


def convert_electric_constraints(
    case: NewaveCase,
    id_map: NewaveIdMap,
    allocator: ConstraintIdAllocator | None = None,
) -> ElectricConstraintResult | None:
    """Convert electric constraints from restricao-eletrica.csv and RE.DAT.

    ``restricao-eletrica.csv`` provides constraints for the individualised
    period (first ~12 stages).  ``RE.DAT`` provides post-individualised
    bounds.  Both sources register every limit with a start and an end
    period, and a bound is emitted only for the stages its own registration
    covers: a constraint declared for part of the horizon is absent from the
    rest of it, except that from the cutoff of a horizon that differs from the
    deck's each stage repeats the stage in its calendar month among the 12
    before the cutoff, or the stage before the cutoff for a limit that enters
    after that month and continues past the cutoff.

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID mapping.
    allocator:
        Shared id source; defaults to a fresh :class:`ConstraintIdAllocator`
        (ids from 0) when omitted. The pipeline threads one instance across
        every emitter so IDs do not collide with VminOP constraints.

    Returns
    -------
    ElectricConstraintResult | None
        The constraints, or ``None`` if no constraints are found. The bounds
        table has schema ``(constraint_id: INT32, stage_id: INT32, block_id:
        INT32, bound_lower: DOUBLE, bound_upper: DOUBLE)`` — each row is
        single-sided (a ``<=`` ceiling or a ``>=`` floor, never both), so
        exactly one endpoint is populated per row, and carries the limit as
        the source declares it. The expressions are
        :meth:`_Formulas.expression_records` of the constraints kept.
    """
    re_path, has_re_dat = _enabled_electric_sources(case)
    if re_path is None and not has_re_dat:
        _LOG.debug("No electric constraints found; skipping.")
        return None

    sources, grid = _read_electric_sources(case, re_path, has_re_dat=has_re_dat)
    if not sources.formulas and not sources.re_conjuntos:
        _LOG.debug("No electric constraints found; skipping.")
        return None

    idle_hydros = case.idle_hydro_codes
    formulas = _Formulas({}, {})
    if re_path is not None and sources.formulas:
        formulas = _translate_formulas(
            sources.formulas,
            _entity_tables(id_map, line_ids(case), idle_hydros),
            re_path,
        )

    eletri_penalty = _resolve_eletri_penalty(case)
    slack_config = (
        soft_slack(eletri_penalty, "per_hour") if eletri_penalty > 0.0 else hard_slack()
    )

    allocator = allocator or ConstraintIdAllocator()
    builder = GenericConstraintBuilder(allocator)

    # Loop-accumulate-then-emit-once: one record per dropped term / skipped
    # constraint, grouped by kind and emitted once after the loop (see
    # converters/thermal.py's _GtminRecord idiom).
    elec_term_skips: list[_ElectricTermSkip] = []
    elec_constraint_skips: list[_ElectricConstraintSkip] = []
    demand_in_cmo: list[tuple[int, str]] = []
    kept: list[int] = []

    for cod in sorted(set(sources.formulas) | set(sources.re_conjuntos)):
        expression = _electric_expression(
            cod, formulas, sources, id_map, idle_hydros, elec_term_skips
        )
        if isinstance(expression, _ElectricConstraintSkip):
            elec_constraint_skips.append(expression)
            continue

        bounds = _electric_bounds(cod, sources, grid.horizon)
        if not bounds.has_sup and not bounds.has_inf:
            elec_constraint_skips.append(_ElectricConstraintSkip(cod, "unbounded"))
            continue

        _add_electric_constraint(
            builder, cod, expression.text, slack_config, bounds, grid
        )
        demand_in_cmo.extend((cod, term) for term in expression.load_terms)
        kept.append(cod)

    _emit_electric_term_skips(elec_term_skips)
    _emit_electric_constraint_skips(elec_constraint_skips)
    if demand_in_cmo:
        emit(
            load_term_diagnostic(
                "electric-constraint-demand-in-cmo",
                demand_in_cmo,
                source="restricao-eletrica.csv",
            ),
            logger=_LOG,
        )

    result = builder.result()
    if result is None:
        return None

    _LOG.info(
        "Generated %d electric constraints with %d bounds "
        "(individualizado cutoff at stage %d).",
        len(result.constraints),
        result.bounds.num_rows,
        grid.cutoff,
    )

    return ElectricConstraintResult(
        result.constraints, result.bounds, formulas.expression_records(kept)
    )


@dataclass(frozen=True)
class _ElectricSources:
    """restricao-eletrica.csv's and RE.DAT's electric constraints, by constraint code."""

    formulas: dict[int, str]
    horizons: dict[int, tuple[_YearMonth, _YearMonth]]
    csv_bounds: dict[int, list[_ElectricLimit]]
    re_conjuntos: dict[int, list[int]]
    re_dat_bounds: dict[int, dict[tuple[int, int], float]]
    re_dat_reach: dict[int, frozenset[int]]


class _ElectricGrid(NamedTuple):
    """The stage/block grid electric bounds are laid on."""

    horizon: StudyHorizon
    num_patamares: int
    cutoff: int
    """First post-individualizado stage (:func:`_get_individualizado_cutoff`)."""


class _ElectricBounds(NamedTuple):
    """One electric constraint's limits by ``(stage_id, block_id)``, per source."""

    csv_sup: dict[tuple[int, int], float]
    csv_inf: dict[tuple[int, int], float]
    re_sup: dict[tuple[int, int], float]
    csv_span: tuple[int, int]
    """First and last stage of the constraint's restricao-eletrica.csv lifetime."""
    re_reach: frozenset[int]
    """Blocks whose RE.DAT bound at the stage before the cutoff continues past it."""

    @property
    def has_sup(self) -> bool:
        return bool(self.csv_sup) or bool(self.re_sup)

    @property
    def has_inf(self) -> bool:
        return bool(self.csv_inf)


class _BlockStages(NamedTuple):
    """The stages on which each limit holds a cell in one block."""

    re_sup: frozenset[int]
    csv_sup: frozenset[int]
    csv_inf: frozenset[int]


def _enabled_electric_sources(case: NewaveCase) -> tuple[Path | None, bool]:
    """restricao-eletrica.csv's path and whether RE.DAT is read, per dger.dat."""
    switches = case.switches
    re_path = case.files.restricao_eletrica
    if re_path is not None and not switches.restricao_eletrica.on:
        emit(switch_off_diagnostic(switches.restricao_eletrica), logger=_LOG)
        re_path = None
    has_re_dat = case.files.re_dat is not None
    if has_re_dat and not switches.re_dat.on:
        emit(switch_off_diagnostic(switches.re_dat), logger=_LOG)
        has_re_dat = False
    return re_path, has_re_dat


def _read_electric_sources(
    case: NewaveCase, re_path: Path | None, *, has_re_dat: bool
) -> tuple[_ElectricSources, _ElectricGrid]:
    """Read restricao-eletrica.csv and RE.DAT, and the grid they are laid on."""
    formulas: dict[int, str] = {}
    horizons: dict[int, tuple[_YearMonth, _YearMonth]] = {}
    csv_bounds: dict[int, list[_ElectricLimit]] = {}
    if re_path is not None and (restricoes := case.restricao_eletrica) is not None:
        unread = unread_lines_diagnostic(re_path, restricoes.data)
        if unread is not None:
            emit(unread, logger=_LOG)
        formulas, horizons, csv_bounds = _read_restricao_eletrica(restricoes, re_path)

    horizon = case.horizon
    patamar = case.patamar
    num_patamares: int = patamar.numero_patamares or 1
    cutoff = _get_individualizado_cutoff(case, horizon.start_year, horizon.start_month)

    re_conjuntos: dict[int, list[int]] = {}
    re_dat_bounds: dict[int, dict[tuple[int, int], float]] = {}
    re_dat_reach: dict[int, frozenset[int]] = {}
    if has_re_dat:
        re_conjuntos, re_dat_bounds, re_dat_reach = _parse_re_dat(
            case,
            horizon.start_year,
            horizon.start_month,
            horizon.cutoff_stage,
            num_patamares,
        )

    sources = _ElectricSources(
        formulas, horizons, csv_bounds, re_conjuntos, re_dat_bounds, re_dat_reach
    )
    return sources, _ElectricGrid(horizon, num_patamares, cutoff)


def _resolve_eletri_penalty(case: NewaveCase) -> float:
    """The electric slack penalty in R$/MWh.

    Raises:
        FieldParseError: no ELETRI is read and :func:`deficit_curves` refuses
            the deficit curve.
    """
    # Read ELETRI penalty from PENALID.DAT for slack costs. The source model manual v29
    # §3.24: ELETRI is energy-domain (R$/MWh) and applies only in individualized
    # periods. When absent in PENALID.DAT, the source model considers the constraint
    # only in the final simulation — novomodelo has no equivalent nuance, so we keep the
    # slack enabled at the source model's hard tier (``hard_tier_cost``) so RE_*
    # constraints stay soft but very expensive to violate.
    eletri_penalty: float | None = None
    if case.files.penalid is not None:
        try:
            penalid = case.penalid
            df_pen = penalid.penalidades if penalid is not None else None
            if df_pen is not None and not df_pen.empty:
                eletri = df_pen[
                    (df_pen["variavel"] == "ELETRI")
                    & (df_pen["patamar_penalidade"] == 1)
                ]
                vals = eletri["valor_R$_MWh"].dropna()
                if not vals.empty:
                    eletri_penalty = float(vals.iloc[0])
        except (OSError, ValueError, KeyError) as exc:
            emit(
                Diagnostic(
                    code="electric-penalty-unreadable",
                    severity=Severity.WARNING,
                    category=_CATEGORY,
                    title="ELETRI penalty could not be read",
                    summary=(
                        "The ELETRI penalty of penalid.dat could not be read, "
                        "so the conversion prices violations of the electric "
                        "constraints at ten times the highest deficit cost."
                    ),
                    notes=[f"Reason: {exception_reason(exc)}"],
                ),
                logger=_LOG,
            )

    if eletri_penalty is None:
        return hard_tier_cost(deficit_curves(case).max_cost)
    return eletri_penalty


def _electric_expression(
    cod: int,
    formulas: _Formulas,
    sources: _ElectricSources,
    id_map: NewaveIdMap,
    idle_hydros: AbstractSet[int],
    term_skips: list[_ElectricTermSkip],
) -> _ElectricExpression | _ElectricConstraintSkip:
    """Constraint ``cod``'s expression, its restricao-eletrica.csv formula
    translated when it has one (:func:`_formula_expression`), else the sum of
    its RE.DAT plants' ``hydro_generation``, or the constraint's skip
    (:func:`_expression_or_skip`)."""
    translation = formulas.translations.get(cod)
    if translation is not None:
        return _formula_expression(cod, translation, term_skips)

    skips: list[_ElectricTermSkip] = []
    terms: list[tuple[float, str]] = []
    for plant_code in sorted(sources.re_conjuntos[cod]):
        try:
            novomodelo_id = id_map.hydro_id(plant_code)
        except KeyError:
            skips.append(
                _ElectricTermSkip(
                    constraint_code=cod,
                    kind=_unmapped_hydro_kind(plant_code, idle_hydros),
                    source="re.dat",
                    plant_code=plant_code,
                )
            )
            continue
        terms.append((1.0, f"hydro_generation({novomodelo_id})"))
    return _expression_or_skip(cod, render_expression(terms), skips, term_skips)


def _electric_bounds(
    cod: int, sources: _ElectricSources, horizon: StudyHorizon
) -> _ElectricBounds:
    """Constraint ``cod``'s restricao-eletrica.csv limits and RE.DAT ceilings.

    A csv limit is clipped to the constraint's ``RE-HORIZ-PER`` window, or to the
    study years when it declares none, and to the stages before the cutoff of a
    horizon that differs from the deck's; from the cutoff the csv's part repeats
    only while that window covers the stage before it.
    """
    csv_sup: dict[tuple[int, int], float] = {}
    csv_inf: dict[tuple[int, int], float] = {}
    start_year = horizon.start_year
    start_month = horizon.start_month

    horiz_ini, horiz_fin = sources.horizons.get(
        cod, ((start_year, start_month), (start_year + horizon.num_anos - 1, 12))
    )

    for limit in sources.csv_bounds.get(cod, []):
        block_id = limit.block - 1  # 1-based -> 0-based
        for sid in _stage_ids_between(
            max(limit.first, horiz_ini),
            min(limit.last, horiz_fin),
            start_year=start_year,
            start_month=start_month,
        ):
            if 0 <= sid < horizon.total_stages and not horizon.after_cutoff(sid):
                if limit.upper is not None:
                    csv_sup[(sid, block_id)] = limit.upper
                if limit.lower is not None:
                    csv_inf[(sid, block_id)] = limit.lower

    return _ElectricBounds(
        csv_sup,
        csv_inf,
        sources.re_dat_bounds.get(cod, {}),
        (horizon.stage_of(*horiz_ini), horizon.stage_of(*horiz_fin)),
        sources.re_dat_reach.get(cod, frozenset()),
    )


def _add_electric_constraint(
    builder: GenericConstraintBuilder,
    cod: int,
    expression: str,
    slack: dict[str, object],
    bounds: _ElectricBounds,
    grid: _ElectricGrid,
) -> None:
    """Add ``RE_{cod}``'s ceiling and floor and one row per declared (stage, block).

    The ceiling is RE.DAT's from the individualizado cutoff on and the csv's
    elsewhere; the floor is the csv's. From the cutoff of a horizon that differs
    from the deck's a stage repeats the cell of
    :meth:`StudyHorizon.bound_source_stage`, the csv's part only while the
    constraint's lifetime covers the stage before the cutoff.
    """
    sup_id: int | None = None
    inf_id: int | None = None

    if bounds.has_sup:
        sup_id = builder.add_constraint(
            name=f"RE_{cod}",
            description=f"Electric constraint {cod}",
            expression=expression,
            slack=slack,
        )
    if bounds.has_inf:
        inf_id = builder.add_constraint(
            name=f"RE_{cod}",
            description=f"Electric constraint {cod}",
            expression=expression,
            slack=slack,
        )

    block_stages = [
        _BlockStages(
            *(
                frozenset(s for s, b in cells if b == block_id)
                for cells in (bounds.re_sup, bounds.csv_sup, bounds.csv_inf)
            )
        )
        for block_id in range(grid.num_patamares)
    ]

    for stage_id in range(grid.horizon.total_stages):
        for block_id in range(grid.num_patamares):
            sup_val, inf_val = _cell_limits(
                bounds, grid, stage_id, block_id, block_stages[block_id]
            )
            if sup_id is not None and sup_val is not None:
                builder.add_bound_row(
                    sup_id,
                    stage_id=stage_id,
                    block_id=block_id,
                    lower=None,
                    upper=sup_val,
                )
            if inf_id is not None and inf_val is not None:
                builder.add_bound_row(
                    inf_id,
                    stage_id=stage_id,
                    block_id=block_id,
                    lower=inf_val,
                    upper=None,
                )


def _cell_limits(
    bounds: _ElectricBounds,
    grid: _ElectricGrid,
    stage_id: int,
    block_id: int,
    stages: _BlockStages,
) -> tuple[float | None, float | None]:
    """The ceiling and floor of one (stage, block), each read at its source stage."""
    horizon = grid.horizon
    first, last = bounds.csv_span
    cutoff_stage = horizon.cutoff_stage
    csv_lives = not horizon.after_cutoff(stage_id) or first <= cutoff_stage - 1 <= last

    def csv_limit(
        cells: dict[tuple[int, int], float], in_force: frozenset[int]
    ) -> float | None:
        if not csv_lives:
            return None
        source = horizon.bound_source_stage(
            stage_id, in_force, reaches_cutoff=last >= cutoff_stage, entry=first
        )
        return None if source is None else cells[(source, block_id)]

    re_source = horizon.bound_source_stage(
        stage_id, stages.re_sup, reaches_cutoff=block_id in bounds.re_reach
    )
    ceiling = (
        bounds.re_sup[(re_source, block_id)]
        if re_source is not None and re_source >= grid.cutoff
        else csv_limit(bounds.csv_sup, stages.csv_sup)
    )
    return ceiling, csv_limit(bounds.csv_inf, stages.csv_inf)


#: ``(code, title, summary)`` of each kind of plant term outside the case,
#: worded for what its cause's treatment does with the constraint.
_PLANT_TERM_SKIPS: dict[_TermSkipKind, tuple[str, str, str]] = {
    "hydro-idle": (
        "electric-constraint-term-idle-plant",
        "Electric-constraint terms on hydro plants that generate nothing left out",
        "The listed electric-constraint terms name a confhd.dat plant the case "
        "leaves out because it generates nothing: a fictitious plant, an NC "
        "plant or an NE plant with no row in exph.dat. The conversion leaves "
        "the term out and keeps the rest of the constraint.",
    ),
    "hydro-unmapped": (
        "electric-constraint-hydro-unmapped",
        "Electric constraints on hydro plants outside the case not converted",
        "The listed electric constraints have a term on a hydro plant the "
        "case does not hold: one confhd.dat does not declare, or an NE plant "
        "with unit rows but no filling row in exph.dat. The conversion leaves "
        "each constraint out rather than convert it without the term, so the "
        "case runs without these limits.",
    ),
    "thermal-unmapped": (
        "electric-constraint-thermal-unmapped",
        "Electric constraints on thermals outside the case not converted",
        "The listed electric constraints have a term on a thermal plant "
        "conft.dat does not declare. The conversion leaves each constraint "
        "out rather than convert it without the term, so the case runs "
        "without these limits.",
    ),
}


def _emit_electric_term_skips(skips: list[_ElectricTermSkip]) -> None:
    """Emit one diagnostic per kind of electric-constraint term outside the
    case, at its cause's severity."""
    if not skips:
        return
    by_kind: dict[_TermSkipKind, list[_ElectricTermSkip]] = defaultdict(list)
    for skip in skips:
        by_kind[skip.kind].append(skip)

    for kind, (code, title, summary) in _PLANT_TERM_SKIPS.items():
        plant_skips = by_kind.get(kind, [])
        if plant_skips:
            emit(
                Diagnostic(
                    code=code,
                    severity=_TERM_SKIP_CAUSE[kind].severity,
                    category=_CATEGORY,
                    title=f"{title} ({len(plant_skips)})",
                    summary=summary,
                    table=DiagnosticTable(
                        columns=["Constraint", "Plant code", "Source"],
                        rows=[
                            [s.constraint_code, s.plant_code, s.source]
                            for s in plant_skips
                        ],
                        justify=["right", "right", "left"],
                    ),
                ),
                logger=_LOG,
            )

    no_line = by_kind.get("no-line", [])
    if no_line:
        emit(
            Diagnostic(
                code="electric-constraint-interchange-no-line",
                severity=OutsideTerm.NO_LINE.severity,
                category=_CATEGORY,
                title=(
                    "Electric-constraint terms on subsystems without interchange "
                    f"({len(no_line)})"
                ),
                summary=(
                    "The listed electric-constraint interchange terms "
                    "name a subsystem pair with no interchange limit in "
                    "sistema.dat, so no flow runs between them and the "
                    "conversion leaves the term out."
                ),
                table=DiagnosticTable(
                    columns=["Constraint", "From", "To"],
                    rows=[[s.constraint_code, s.sys_from, s.sys_to] for s in no_line],
                    justify=["right", "right", "right"],
                ),
            ),
            logger=_LOG,
        )


def _emit_electric_constraint_skips(skips: list[_ElectricConstraintSkip]) -> None:
    """Emit the constraints left out: those with a term the case cannot carry
    (``electric-constraint-term-unsupported``), with no term it can
    (``electric-constraint-skipped``) and with no limit
    (``electric-constraint-unbounded``)."""
    unsupported = sorted(
        (s for s in skips if s.kind == "unsupported"), key=lambda s: s.constraint_code
    )
    termless = sorted(s.constraint_code for s in skips if s.kind == "termless")
    unbounded = sorted(s.constraint_code for s in skips if s.kind == "unbounded")
    if unsupported:
        emit(
            Diagnostic(
                code="electric-constraint-term-unsupported",
                severity=Severity.WARNING,
                category=_CATEGORY,
                title=(
                    "Electric constraints with an unsupported term not converted "
                    f"({len(unsupported)})"
                ),
                summary=(
                    "The listed electric constraints of restricao-eletrica.csv "
                    "have a term the case cannot carry, so the conversion leaves "
                    "them out and the case runs without these limits."
                ),
                table=DiagnosticTable(
                    columns=["Constraint", "Term", "Reason"],
                    rows=[[s.constraint_code, s.term, s.reason] for s in unsupported],
                    justify=["right", "left", "left"],
                ),
            ),
            logger=_LOG,
        )
    if termless:
        emit(
            Diagnostic(
                code="electric-constraint-skipped",
                severity=Severity.WARNING,
                category=_CATEGORY,
                title=f"Electric constraints without a term not converted ({len(termless)})",
                summary=(
                    "The listed electric constraints write no generation or "
                    "interchange term, or none left once the terms that are "
                    "zero in the source model too are left out, so the "
                    "conversion leaves them out."
                ),
                table=DiagnosticTable(
                    columns=["Constraint"],
                    rows=[[code] for code in termless],
                    justify=["right"],
                ),
            ),
            logger=_LOG,
        )
    if unbounded:
        emit(
            Diagnostic(
                code="electric-constraint-unbounded",
                severity=Severity.INFO,
                category=_CATEGORY,
                title=f"Electric constraints without a limit not converted ({len(unbounded)})",
                summary=(
                    "The listed electric constraints have no limit on "
                    "any stage, so they cannot bind and the conversion leaves "
                    "them out."
                ),
                table=DiagnosticTable(
                    columns=["Constraint"],
                    rows=[[code] for code in unbounded],
                    justify=["right"],
                ),
            ),
            logger=_LOG,
        )


# ---------------------------------------------------------------------------
# Flow constraints from restricao-vazao.csv
# ---------------------------------------------------------------------------


def _flow_limit(value: object, cod: int, path: Path) -> float | None:
    """An ``RHQ-LIM-FORM-PER-PAT`` limit in m³/s, ``None`` when unbounded: a
    blank field or a value at or past the unbounded sentinel (manual §3.47.2).

    Raises:
        FieldParseError: the limit is not a number.
    """
    if is_na(value) or not str(value).strip():
        return None
    text = str(value).strip()
    try:
        limit = float(text)
    except ValueError as err:
        raise FieldParseError(
            f"{path.name}: constraint {cod} has the RHQ-LIM-FORM-PER-PAT limit "
            f"{text!r}, which is not a number",
            path=str(path),
            field="RHQ-LIM-FORM-PER-PAT",
        ) from err
    return limit if is_bounded(limit) else None


def _flow_row_code(
    row: dict[str, object], record: str, codes: AbstractSet[int], path: Path
) -> int:
    """The constraint code of one *record* line of restricao-vazao.csv.

    Raises:
        FieldParseError: no ``RHQ`` line of *codes* gives the constraint a formula.
    """
    cod = as_int(row["codigo_restricao"])
    if cod not in codes:
        raise FieldParseError(
            f"{path.name} has a {record} line whose constraint {cod} has no "
            "formula in the file; it needs an RHQ line",
            path=str(path),
            field=record,
        )
    return cod


def _read_flow_limits(
    restricoes: Restricoes, path: Path, codes: AbstractSet[int]
) -> tuple[dict[int, tuple[_YearMonth, _YearMonth]], dict[int, list[_ElectricLimit]]]:
    """restricao-vazao.csv's horizons (``RHQ-HORIZ-PER``) and limits
    (``RHQ-LIM-FORM-PER-PAT``), by constraint code.

    Raises:
        SourceFileError: a record lacks a field the conversion needs.
        FieldParseError: a record names a constraint outside *codes*, the codes
            of the ``RHQ`` lines, or a limit is not a number.
    """
    horizons: dict[int, tuple[_YearMonth, _YearMonth]] = {}
    for row in _electric_rows(
        restricoes.rhq_horiz_per(df=True),
        "RHQ-HORIZ-PER",
        ("codigo_restricao", "data_inicio", "data_fim"),
        path,
    ):
        cod = _flow_row_code(row, "RHQ-HORIZ-PER", codes, path)
        horizons[cod] = (_year_month(row["data_inicio"]), _year_month(row["data_fim"]))
    limits: dict[int, list[_ElectricLimit]] = defaultdict(list)
    for row in _electric_rows(
        restricoes.rhq_lim_form_per_pat(df=True),
        "RHQ-LIM-FORM-PER-PAT",
        ("codigo_restricao", "data_inicio", "data_fim", "patamar"),
        path,
    ):
        cod = _flow_row_code(row, "RHQ-LIM-FORM-PER-PAT", codes, path)
        limits[cod].append(
            _ElectricLimit(
                first=_year_month(row["data_inicio"]),
                last=_year_month(row["data_fim"]),
                block=as_int(row["patamar"]),
                lower=_flow_limit(row["limite_inferior"], cod, path),
                upper=_flow_limit(row["limite_superior"], cod, path),
            )
        )
    return horizons, dict(limits)


def _flow_slots(
    limits: list[_ElectricLimit],
    window: tuple[_YearMonth, _YearMonth],
    horizon: StudyHorizon,
    cutoff: int,
) -> list[Slot]:
    """One slot per (stage, block) the *limits* cover within *window*, stage-major.

    Only stages before *cutoff*, the first stage after the individualized
    period, are written: NEWAVE applies RHQ constraints in that period only. On
    a stage and block more than one limit covers, the later row wins.
    """
    cells: dict[tuple[int, int], tuple[float | None, float | None]] = {}
    for limit in limits:
        for sid in _stage_ids_between(
            max(limit.first, window[0]),
            min(limit.last, window[1]),
            start_year=horizon.start_year,
            start_month=horizon.start_month,
        ):
            if (
                0 <= sid < horizon.total_stages
                and sid < cutoff
                and not horizon.after_cutoff(sid)
            ):
                cells[(sid, limit.block - 1)] = (limit.lower, limit.upper)
    return [
        (sid, block_id, lower, upper)
        for (sid, block_id), (lower, upper) in sorted(cells.items())
    ]


def convert_flow_constraints(
    case: NewaveCase,
    id_map: NewaveIdMap,
    allocator: ConstraintIdAllocator | None = None,
    *,
    prod_media_sin: float,
) -> GenericConstraintResult | None:
    """Convert restricao-vazao.csv's hydraulic flow constraints (``RHQ``) to
    generic constraints.

    Each constraint with a translatable formula and a limit becomes one
    two-sided ``RHQ_{code}`` constraint, soft at :func:`rhq_slack_cost`, with
    a bound row per (stage, block) its ``RHQ-LIM-FORM-PER-PAT`` limits cover
    within its ``RHQ-HORIZ-PER`` window, the study years when it has none. A
    blank limit, or one at or past the unbounded sentinel, is no limit.

    Args:
        allocator: The id source the pipeline threads across every emitter so
            ids stay contiguous; a fresh one (ids from 0) when omitted.
        prod_media_sin: Mean SIN productivity in MW/(m³/s), which turns the
            slack price from R$/MWh into R$/(m³/s·h).

    Returns:
        The constraints and their bounds, or ``None`` when the deck has no
        restricao-vazao.csv, ``dger.dat`` switches it off, or no constraint
        is left to write. A constraint with a term on an entity the case does
        not hold (``rhq-constraint-skipped``) or with no limit on any stage it
        covers (``rhq-constraint-unbounded``) is left out and takes no id.

    Raises:
        UnsupportedSourceError: the file holds ``RHQ-LS-LPP-VOLI`` lines.
        SourceFileError: a record lacks a field the conversion needs.
        FieldParseError: a formula is malformed or not linear, a record names a
            constraint with no ``RHQ`` line, or a limit is not a number.
    """
    path = case.files.restricao_vazao
    if path is None:
        return None
    switch = case.switches.restricao_vazao
    if not switch.on:
        emit(switch_off_diagnostic(switch), logger=_LOG)
        return None
    if (restricoes := case.restricao_vazao) is None:
        return None
    unread = unread_lines_diagnostic(path, restricoes.data)
    if unread is not None:
        emit(unread, logger=_LOG)

    translations = translate_flow_formulas(case, id_map)
    horizons, limits = _read_flow_limits(restricoes, path, translations.keys())
    if not translations:
        return None

    horizon = case.horizon
    cutoff = _get_individualizado_cutoff(case, horizon.start_year, horizon.start_month)
    study_years = (
        (horizon.start_year, horizon.start_month),
        (horizon.start_year + horizon.num_anos - 1, 12),
    )
    slack = soft_slack(rhq_slack_cost(case, prod_media_sin=prod_media_sin), "per_hour")
    builder = GenericConstraintBuilder(allocator or ConstraintIdAllocator())

    skipped: list[tuple[int, str, str]] = []
    unbounded: list[int] = []
    for cod, translation in translations.items():
        if translation.drops_constraint:
            skipped.extend(
                (cod, hit.term, f"the case has no {hit.missing}")
                for hit in translation.outside
                if hit.cause.drops_constraint
            )
            continue
        added = builder.add(
            name=f"RHQ_{cod}",
            description=f"Flow constraint {cod} of restricao-vazao.csv",
            expression=translation.text,
            slack=slack,
            slots=_flow_slots(
                limits.get(cod, []), horizons.get(cod, study_years), horizon, cutoff
            ),
        )
        if added is None:
            unbounded.append(cod)

    _emit_flow_constraint_skips(skipped, unbounded)

    result = builder.result()
    if result is None:
        return None

    _LOG.info(
        "Generated %d flow constraints with %d bounds "
        "(individualizado cutoff at stage %d).",
        len(result.constraints),
        result.bounds.num_rows,
        cutoff,
    )
    return result


def _emit_flow_constraint_skips(
    skipped: list[tuple[int, str, str]], unbounded: list[int]
) -> None:
    """Emit the flow constraints left out: those with a term on an entity the
    case does not hold, one ``(constraint, term, reason)`` row per term
    (``rhq-constraint-skipped``), and those with no limit
    (``rhq-constraint-unbounded``)."""
    if skipped:
        rows = list(dict.fromkeys(skipped))
        emit(
            Diagnostic(
                code="rhq-constraint-skipped",
                severity=Severity.WARNING,
                category=_CATEGORY,
                title=(
                    "Flow constraints with a term outside the case not converted "
                    f"({len({cod for cod, _, _ in rows})})"
                ),
                summary=(
                    "The listed flow constraints of restricao-vazao.csv have a "
                    "term on an entity the case does not hold. The conversion "
                    "leaves each constraint out rather than convert it without "
                    "the term, so the case runs without these limits."
                ),
                table=DiagnosticTable(
                    columns=["Constraint", "Term", "Reason"],
                    rows=[list(row) for row in rows],
                    justify=["right", "left", "left"],
                ),
                remediation=(
                    "Correct each listed code in restricao-vazao.csv, or remove "
                    "the term or the constraint."
                ),
            ),
            logger=_LOG,
        )
    if unbounded:
        emit(
            Diagnostic(
                code="rhq-constraint-unbounded",
                severity=Severity.INFO,
                category=_CATEGORY,
                title=f"Flow constraints without a limit not converted ({len(unbounded)})",
                summary=(
                    "The listed flow constraints of restricao-vazao.csv have no "
                    "limit on any stage of the individualized period, so they "
                    "cannot bind and the conversion leaves them out."
                ),
                table=DiagnosticTable(
                    columns=["Constraint"],
                    rows=[[cod] for cod in unbounded],
                    justify=["right"],
                ),
            ),
            logger=_LOG,
        )


# ---------------------------------------------------------------------------
# AGRINT.DAT — Exchange group constraints
# ---------------------------------------------------------------------------


def _agrint_tables(
    agrint: Agrint, num_patamares: int
) -> tuple[
    dict[int, list[tuple[int, int, float]]],  # group_id -> [(A, B, coeff)]
    list[tuple[int, int, int, int | None, int | None, list[float]]],
    # (group_id, mi, anoi, mf|None, anof|None, [lim per patamar]), in file order
]:
    """``agrint.dat``'s groups and limit records, one limit per deck block.

    A blank block column repeats the previous block's limit.

    Raises:
        FieldParseError: a limit record whose first block column is blank.
    """
    groups_df = agrint.agrupamentos
    limits_df = agrint.limites_agrupamentos
    if groups_df is None or limits_df is None:
        return {}, []

    groups: dict[int, list[tuple[int, int, float]]] = {}
    for group_id, de, para, coefficient in zip(
        groups_df["agrupamento"],
        groups_df["submercado_de"],
        groups_df["submercado_para"],
        groups_df["coeficiente"],
        strict=True,
    ):
        groups.setdefault(as_int(group_id), []).append(
            (as_int(de), as_int(para), as_float(coefficient))
        )

    limits: list[tuple[int, int, int, int | None, int | None, list[float]]] = []
    record_number = (limits_df["patamar"] == 1).cumsum()
    for _, record in limits_df.groupby(record_number, sort=False):
        first = record.iloc[0]
        group_id = as_int(first["agrupamento"])
        values = (
            record.set_index("patamar")["valor"]
            .reindex(range(1, num_patamares + 1))
            .ffill()
        )
        if values.isna().any():
            raise FieldParseError(
                f"agrint.dat: a limit record of group {group_id} has no first block limit",
                path="agrint.dat",
                field="LIMITES POR GRUPO",
            )
        start = as_timestamp(first["data_inicio"])
        end = None if is_na(first["data_fim"]) else as_timestamp(first["data_fim"])
        limits.append(
            (
                group_id,
                start.month,
                start.year,
                None if end is None else end.month,
                None if end is None else end.year,
                [float(v) for v in values],
            )
        )
    return groups, limits


def convert_agrint_constraints(
    case: NewaveCase,
    id_map: NewaveIdMap,
    allocator: ConstraintIdAllocator | None = None,
) -> GenericConstraintResult | None:
    """Convert AGRINT.DAT exchange group constraints to Novomodelo generic constraints.

    Each group in AGRINT.DAT defines a weighted sum of directional interchange
    flows.  Each group becomes one hard ``<=`` generic constraint (no slack).
    Bounds are stored per (constraint_id, stage_id, block_id).

    Parameters
    ----------
    case:
        Parsed the source model case.
    id_map:
        Entity ID mapping (used indirectly via ``line_ids``).
    allocator:
        Shared id source; defaults to a fresh :class:`ConstraintIdAllocator`
        (ids from 0) when omitted. The pipeline threads one instance across
        every emitter so IDs do not collide with other constraints.

    Returns
    -------
    tuple[list[dict], pa.Table] | None
        A ``(constraints_list, bounds_table)`` pair, or ``None`` if
        ``agrint.dat`` is absent or contains no valid constraints.
        ``bounds_table`` has schema
        ``(constraint_id: INT32, stage_id: INT32, block_id: INT32,
        bound_lower: DOUBLE, bound_upper: DOUBLE)``. Every AGRINT constraint
        is ``<=``, so ``bound_lower`` is always null.
    """
    if case.files.agrint is None:
        _LOG.debug("agrint.dat not found; skipping AGRINT constraints.")
        return None
    if not case.switches.agrint.on:
        emit(switch_off_diagnostic(case.switches.agrint), logger=_LOG)
        return None

    patamar_ag = case.patamar
    num_patamares_ag: int = patamar_ag.numero_patamares or 1

    agrint = case.agrint
    if agrint is None:
        return None
    groups, limits = _agrint_tables(agrint, num_patamares_ag)
    if not groups or not limits:
        return None

    horizon = case.horizon
    line_id_map = line_ids(case)

    allocator = allocator or ConstraintIdAllocator()
    builder = GenericConstraintBuilder(allocator)

    # Loop-accumulate-then-emit-once: one record per dropped term / empty
    # group, emitted once after the loop (see converters/thermal.py's
    # _GtminRecord idiom).
    agrint_term_skips: list[_AgrintTermSkip] = []
    agrint_group_skips: list[_AgrintGroupSkip] = []

    for group_id in sorted(groups.keys()):
        expression = _agrint_expression(
            group_id, groups[group_id], line_id_map, agrint_term_skips
        )
        if expression is None:
            agrint_group_skips.append(_AgrintGroupSkip(group_id=group_id))
            continue

        builder.add(
            name=f"AGRINT_{group_id}",
            description=f"Exchange group constraint {group_id}",
            expression=expression,
            slack=hard_slack(),
            slots=_agrint_slots(group_id, limits, horizon),
        )

    _emit_agrint_term_skips(agrint_term_skips)
    _emit_agrint_group_skips(agrint_group_skips)

    result = builder.result()
    if result is None:
        return None

    _LOG.info(
        "Generated %d AGRINT group constraints with %d bounds.",
        len(result.constraints),
        result.bounds.num_rows,
    )

    return result


def _agrint_expression(
    group_id: int,
    terms_raw: list[tuple[int, int, float]],
    line_id_map: dict[tuple[int, int], int],
    term_skips: list[_AgrintTermSkip],
) -> str | None:
    """Group ``group_id``'s weighted sum of directional interchange flows.

    Every term whose subsystem pair has no line is recorded on *term_skips*;
    ``None`` when none is left.
    """
    parsed_terms: list[tuple[float, str]] = []
    for a, b, coeff in terms_raw:
        var = _directional_flow(line_id_map, a, b)
        if var is None:
            term_skips.append(_AgrintTermSkip(group_id=group_id, sys_a=a, sys_b=b))
            continue
        parsed_terms.append((coeff, var))
    return render_expression(parsed_terms)


def _agrint_slots(
    group_id: int,
    limits: list[tuple[int, int, int, int | None, int | None, list[float]]],
    horizon: StudyHorizon,
) -> list[Slot]:
    """Group ``group_id``'s ``<=`` limit per (stage, block), study and post-study."""
    start_year = horizon.start_year
    start_month = horizon.start_month
    study_months = horizon.study_months
    num_stages = horizon.total_stages

    # Collect study-period limit rows for this group, keyed by (stage, block).
    # AGRINT has no seasonalize flag: The source model freezes its post-study limits
    # at the last study stage value and ignores any post-study-dated agrint.dat
    # entries (planned future expansion). The pmo.dat "LIMITES DOS AGRUPAMENTOS DE
    # INTERCAMBIO (MWmedio)" block confirms this — its POS row is flat at the last
    # study (December) value. So clamp to the study period here, then freeze the
    # tail.
    group_bounds: dict[tuple[int, int], float] = {}
    for grp, mi, anoi, mf, anof, lims in limits:
        if grp != group_id:
            continue

        if mf is None or anof is None:
            # Open-ended: run to the end of the whole horizon; the study-period
            # filter below drops the post-study stages.
            end_y = start_year + (num_stages - 1 + start_month - 1) // 12
            end_m = (start_month - 1 + num_stages - 1) % 12 + 1
        else:
            end_y, end_m = anof, mf

        # Iterate month by month within [mi/anoi .. end_m/end_y], keeping
        # only the study period (post-study is handled by the freeze below).
        for stage_id in _stage_ids_between(
            (anoi, mi), (end_y, end_m), start_year=start_year, start_month=start_month
        ):
            if 0 <= stage_id < study_months:
                for block_idx, lim_val in enumerate(lims):
                    group_bounds[(stage_id, block_idx)] = lim_val

    # Emit study-period slots.
    slots: list[Slot] = [
        (stage_id, block_idx, None, lim_val)
        for (stage_id, block_idx), lim_val in group_bounds.items()
    ]

    # Freeze the last study stage value through the post-study tail.
    last_study_stage = study_months - 1
    if num_stages > study_months:
        for block_idx in sorted({b for (_, b) in group_bounds}):
            freeze_val = group_bounds.get((last_study_stage, block_idx))
            if freeze_val is None:
                continue
            for stage_id in range(study_months, num_stages):
                slots.append((stage_id, block_idx, None, freeze_val))

    return slots


def _emit_agrint_term_skips(skips: list[_AgrintTermSkip]) -> None:
    """Emit the ``agrint-interchange-no-line`` note, one row per dropped term."""
    if not skips:
        return
    emit(
        Diagnostic(
            code="agrint-interchange-no-line",
            severity=Severity.INFO,
            category=_CATEGORY,
            title=f"agrint.dat terms on subsystems without interchange ({len(skips)})",
            summary=(
                "The listed agrint.dat group terms name a subsystem pair "
                "with no interchange limit in sistema.dat, so no flow runs "
                "between them and the conversion leaves the term out."
            ),
            table=DiagnosticTable(
                columns=["Group", "From", "To"],
                rows=[[s.group_id, s.sys_a, s.sys_b] for s in skips],
                justify=["right", "right", "right"],
            ),
        ),
        logger=_LOG,
    )


def _emit_agrint_group_skips(skips: list[_AgrintGroupSkip]) -> None:
    """Emit the ``agrint-group-empty`` note, one row per dropped group."""
    if not skips:
        return
    emit(
        Diagnostic(
            code="agrint-group-empty",
            severity=Severity.INFO,
            category=_CATEGORY,
            title=f"agrint.dat groups without interchange not converted ({len(skips)})",
            summary=(
                "The listed agrint.dat groups name only subsystem pairs "
                "with no interchange limit in sistema.dat, so the group's flow "
                "is zero and the conversion writes no constraint for it."
            ),
            table=DiagnosticTable(
                columns=["Group"],
                rows=[[s.group_id] for s in skips],
                justify=["right"],
            ),
        ),
        logger=_LOG,
    )
