"""What the shared comparison charts call the sides and series they draw."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChartNames:
    """The names the shared charts print beside ``reference_label``.

    The defaults are those of a source-model comparison: the compared side is
    Novomodelo and the reference series carry the names the source model prints.
    A cost chart's title names its reference series only when that name differs
    from the name of the compared series. An empty code drops its tag from the
    titles that carry it.
    """

    candidate: str = "Novomodelo"
    lower_bound: str = "ZINF"
    upper_bound: str = "ZSUP ITER"
    best_upper_bound: str = "ZSUP"
    immediate_cost: str = "COPER"
    future_cost: str = "CUSTO_FUTURO"
    thermal_cost: str = "CTERM"
    non_thermal_cost: str = "COPER − CTERM"
    immediate_or_thermal_cost: str = "COPER/CTERM"
    system_total: str = "SIN"
    constraint_lhs: str = "LHS"
    spot_price: str = "CMO"
    spot_price_title: str = "CMO"
    training: str = "Policy Training"
    training_in_speedup: str = "policy"
    total_inflow: str = "Total Inflow / QAFLUH"
    stored_energy_code: str = "EARM"
    inflow_energy_code: str = "ENA"
    system_code: str = "SIN"
    both_sides: str = "Both solvers"
    either_side: str = "either model"

    def tag(self, *codes: str) -> str:
        """`` (A / B)`` of the non-empty *codes*, or ``""`` when none is."""
        shown = [code for code in codes if code]
        return f" ({' / '.join(shown)})" if shown else ""


SOURCE_MODEL_NAMES = ChartNames()
