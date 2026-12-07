"""The source model's micro-penalty defaults and the ρ-scaled hydro penalty block."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO

# --- the source model micro-penalties (page 88, current v30) -------------------------
# Energy-domain (R$/MWh) — passed through to novomodelo without conversion. Flow-domain
# (multiplied by ρ_avg before emission) — see `SOURCE_FLOW_MICRO_PENALTIES`.
#
# These are the source model's v30 values verbatim: tiny (~1e-4 R$/MWh) regularization
# costs whose only role is to break LP ties in a fixed merit order (exchange < spillage
# < … < excess), well below any operational or deterrent cost. PCORTEOL is the one
# exception: zero instead of v30's 0.000344, so curtailing a park is the cheapest
# surplus outlet.
PINT = 0.000273  # intercâmbio  → line.exchange_cost
PCORTEOL = 0.0  # corte geração eólica → ncs.curtailment_cost
PEXC = 0.000355  # excesso de energia → bus.excess_cost


@dataclass(frozen=True)
class FlowMicroPenalties:
    """Flow-domain micro-penalties in R$/MWh, before the ×ρ that makes them
    R$/(m³/s·h)."""

    spillage: float  # vertimento → hydro.spillage_cost
    turbined: float  # turbinamento → hydro.turbined_cost (applied to every hydro)
    diversion: float  # volume desviado → hydro.diversion_cost


# Flow-domain (R$/MWh equivalent, multiplied by ρ_avg before emission). Novomodelo's
# `hydro.spillage_cost` covers ALL spillage (reservoir + run-of-river). In the
# *individualized* model (manual §3.24, p.88, "the source model individualizado" column)
# BOTH controllable (pEVERT) and run-of-river (pPFIO) spillage use the same base
# 0.000300 — only the REE-aggregated ("the source model equivalente") column raises
# pEVERT to 0.000327. Novomodelo cases are individualized, so anchor on 0.000300.
SOURCE_FLOW_MICRO_PENALTIES = FlowMicroPenalties(
    spillage=0.000300, turbined=0.000333, diversion=0.000300
)

#: Margin of ``hydro.fpha_violation_cost`` over the deficit plus the GHMIN floor.
_FPHA_ABOVE_FLOOR_MULT = 1.01

# NOTE: when PENALID supplies TURBMN, VAZMIN, TURBMX with the same R$/MWh value
# (typical the source model convention), the resulting
# turbined/outflow-below/outflow-above slack costs share an LP coefficient. Reintroduce
# distinct spacing here if HiGHS degeneracy resurfaces.

# --- Storage-floor and filling-target slacks of a filling plant -------------------
# Novomodelo prices these two storage slacks (R$/hm³) only on a plant with a filling
# schedule: the filling target while it fills, the storage floor once it operates.
# Both are energy-equivalent (× ρ_max_acum × HM3_TO_MWH_PER_RHO), exactly like
# `evaporation_violation_cost`.
#
# filling_target_violation_cost sits a little below the deficit cost
# (energy-equivalent): missing a filling target is undesirable but cheaper than
# load deficit, hence 0.9 × MAX_CUSTO_DEFICIT.
_FILLING_TARGET_DEFICIT_FRACTION = 0.9

# --- Inflow non-negativity -------------------------------------------------
#: ``modeling.inflow_non_negativity.method`` for the source-model track, pinned
#: whatever novomodelo's default is; the DECOMP track pins ``penalty``.
#: ``truncation`` is NEWAVE's handling: the LP sees a negative incremental inflow
#: as zero, at no cost, and the inflow lags keep the raw value.
INFLOW_NON_NEGATIVITY_METHOD = "truncation"

#: ``modeling.inflow_residual.distribution`` for the source-model track: the
#: three-parameter lognormal NEWAVE draws its inflow noise from. The DECOMP track
#: samples no inflow noise, so it leaves novomodelo's ``normal`` default.
INFLOW_RESIDUAL_DISTRIBUTION = "lognormal_3p"


@dataclass(frozen=True)
class FlowMicroCosts:
    """Flow-domain micro-penalties in R$/(m³/s·h), emitted without a productivity factor."""

    spillage_cost: float
    turbined_cost: float
    diversion_cost: float


def hydro_penalty_costs(
    *,
    hard_tier_price: float,
    flow_slack_rho: float,
    rho_max_acum: float,
    penalid_costs: Mapping[str, float],
    max_deficit_cost: float,
    flow_micro_costs: FlowMicroCosts | None = None,
    flow_micro_penalties: FlowMicroPenalties = SOURCE_FLOW_MICRO_PENALTIES,
) -> dict[str, float]:
    """Compute the hydro penalty block for one tier price and productivity pair.

    Pure function shared by both conversion tracks and, on the NEWAVE track, by
    the base block and the per-stage overrides, so the paths never drift: an
    override is exactly the base recomputed with a different productivity pair.

    The caller owns the tier and the flow productivity: ``hard_tier_price``
    (R$/MWh) is the price of a hard slack, ``flow_slack_rho`` (MW/(m³/s)) the ρ of
    the flow slacks. The shared formulas, from the source model manual p.87:

    - ``DESVIO`` / ``VAZMIN`` / ``GHMIN`` / ``TURBMN`` / ``TURBMX`` default to
      ``hard_tier_price`` when ``penalid_costs`` omits them.
    - ``DESVIO`` / ``VOLMIN`` → ``× rho_max_acum`` (water withdrawal, storage
      floor), like evaporation (``hard_tier_price × rho_max_acum``).
    - ``VAZMIN`` / ``TURBMN`` / ``TURBMX`` → ``× flow_slack_rho``.
    - ``GHMIN`` → energy-domain slack, no productivity multiplier.
    - FPHA → ``max(hard_tier_price, 1.01 × (max_deficit_cost + GHMIN))``.
    - Without ``VOLMIN``, the storage floor is evaporation ``× HM3_TO_MWH_PER_RHO``,
      the largest hydro slot: the LP draws a reservoir below its floor only as a
      last resort.
    - ``flow_slack_rho`` scales ``flow_micro_penalties`` (default ``pEVERT``, ``pTURB`` and
      ``pCDESV``) when ``flow_micro_costs`` is ``None``; a given ``flow_micro_costs`` is flat.

    The returned dict preserves the key order of ``penalties.json:hydro``, without
    the inflow slack, which each track prices itself.
    """
    desvio_mwh = penalid_costs.get("DESVIO", hard_tier_price)
    vazmin_mwh = penalid_costs.get("VAZMIN", hard_tier_price)
    ghmin_mwh = penalid_costs.get("GHMIN", hard_tier_price)
    turbmn_mwh = penalid_costs.get("TURBMN", hard_tier_price)
    turbmx_mwh = penalid_costs.get("TURBMX", hard_tier_price)

    water_withdrawal_cost = desvio_mwh * rho_max_acum
    outflow_below_cost = vazmin_mwh * flow_slack_rho
    outflow_above_cost = turbmx_mwh * flow_slack_rho
    turbined_below_cost = turbmn_mwh * flow_slack_rho
    generation_below_cost = ghmin_mwh  # energy-domain, no productivity factor

    # The hard tier, raised above the deficit plus the GHMIN floor where that is
    # higher (GHMIN defaults to the same tier): generating above a plane must
    # never relieve a deficit and a floor more cheaply than it costs. Novomodelo
    # warns on such a price (semantic.5b.54).
    fpha_cost = max(
        hard_tier_price,
        _FPHA_ABOVE_FLOOR_MULT * (max_deficit_cost + generation_below_cost),
    )

    # Storage floor / filling target: the conversion from the source model R$/MWh to
    # novomodelo R$/hm³ is purely volumetric:
    # 1 hm³ of stored water released through the cascade yields
    #   1e6 m³ × ρ MW/(m³/s) × 1/3600 s/h = (1e6/3600) × ρ MWh
    # so novomodelo_coef = P_R$_MWh × ρ × HM3_TO_MWH_PER_RHO. The 730h/month assumption
    # cancels out — this is dimensional energy-equivalence, not a per-hour rate.
    # ρ here is ρ_max_acum (MAX_PRODTACUM_SIN), per the agreed criterion and
    # matching the evaporation / water-withdrawal slacks (manual p.87).
    #
    # ⚠️ This volumetric (730-cancelling) form is correct ONLY because novomodelo
    # prices these Family-D slots with NO time multiplier (`objective = penalty`).
    # If novomodelo ever prices them with a `× block_hours` term (like the
    # generic/VminOP slack), this conversion becomes wrong: the slack would then
    # need per-stage hours, exactly like the VminOP per-stage penalty in
    # `convert_vminop_constraints`. Keep these two facts in lockstep.
    volmin_mwh = penalid_costs.get("VOLMIN")
    storage_below_cost = (
        volmin_mwh * rho_max_acum * HM3_TO_MWH_PER_RHO
        if volmin_mwh is not None
        else hard_tier_price * rho_max_acum * HM3_TO_MWH_PER_RHO
    )

    # Evaporation has no PENALID variable. The manual's /C_M3S2HM3 step is dropped
    # (only needed for the source model's per-hm³ slot).
    evaporation_cost = hard_tier_price * rho_max_acum

    # filling_target_violation_cost: no PENALID source — always derived. Same
    # volumetric ρ_max_acum × HM3_TO_MWH_PER_RHO form as the storage floor, but a
    # little below the deficit cost (0.9×) rather than at the evaporation tier.
    filling_target_cost = (
        _FILLING_TARGET_DEFICIT_FRACTION
        * max_deficit_cost
        * rho_max_acum
        * HM3_TO_MWH_PER_RHO
    )

    if flow_micro_costs is None:
        spillage_cost = flow_micro_penalties.spillage * flow_slack_rho
        turbined_cost = flow_micro_penalties.turbined * flow_slack_rho
        diversion_cost = flow_micro_penalties.diversion * flow_slack_rho
    else:
        spillage_cost = flow_micro_costs.spillage_cost
        turbined_cost = flow_micro_costs.turbined_cost
        diversion_cost = flow_micro_costs.diversion_cost

    return {
        "spillage_cost": spillage_cost,
        "turbined_cost": turbined_cost,
        "diversion_cost": diversion_cost,
        "storage_violation_below_cost": storage_below_cost,
        "filling_target_violation_cost": filling_target_cost,
        "turbined_violation_below_cost": turbined_below_cost,
        "outflow_violation_below_cost": outflow_below_cost,
        "outflow_violation_above_cost": outflow_above_cost,
        "generation_violation_below_cost": generation_below_cost,
        "fpha_violation_cost": fpha_cost,
        "evaporation_violation_cost": evaporation_cost,
        "water_withdrawal_violation_cost": water_withdrawal_cost,
    }
