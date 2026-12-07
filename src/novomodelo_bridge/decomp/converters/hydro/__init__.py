"""Hydro conversion for DECOMP-like decks (registry ``hidr.dat`` + ``UH``).

Thin facade — re-exports the public API from :mod:`.entity`, :mod:`.bounds`,
:mod:`.turbine_limit`, and :mod:`.productivity`.

Converted scope: faithful registry, cascade, capability, initial storage,
head/productivity, the a-priori turbined-flow limit (:mod:`.turbine_limit`),
reservoir evaporation (the monthly coefficients with ``AC COFEVA``, the ``EV``
reference volume), and the ``VI`` water travel time — a separate dadger
register, not an ``AC`` class, converted in
:mod:`novomodelo_bridge.decomp.converters.travel_time`. The cota-area and
tailrace polynomial overrides (``AC COTARE``/``COTVAZ``) are not converted and
are reported by ``decomp-ac-overrides-deferred``.
The ``AC`` families' own per-deck coverage (which of them a given deck actually
declares) is reported by ``check decomp``
(:mod:`novomodelo_bridge.decomp.preflight`).
"""

from __future__ import annotations

from novomodelo_bridge.decomp.converters.hydro.bounds import (
    _ITAIPU_CODE as _ITAIPU_CODE,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    ITAIPU_GROUP_BY_FREQUENCY_HZ as ITAIPU_GROUP_BY_FREQUENCY_HZ,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    _build_split_unit_groups as _build_split_unit_groups,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    convert_hydro_group_availability as convert_hydro_group_availability,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    convert_itaipu_frequency_max_generation as convert_itaipu_frequency_max_generation,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    convert_itaipu_frequency_min_generation as convert_itaipu_frequency_min_generation,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    itaipu_frequency_group_values as itaipu_frequency_group_values,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    plant_available_power as plant_available_power,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    split_plant_generation_contributions as split_plant_generation_contributions,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    split_plant_group_id as split_plant_group_id,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import (
    stage_availability_factors as stage_availability_factors,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    _downstream_in as _downstream_in,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    _evaporation_coefficients_mm as _evaporation_coefficients_mm,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    _evaporation_flag_codes as _evaporation_flag_codes,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    convert_filling_storage as convert_filling_storage,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    convert_hydros as convert_hydros,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    convert_initial_storage as convert_initial_storage,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    converted_initial_volumes as converted_initial_volumes,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    initial_volume_percentages as initial_volume_percentages,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    read_hidr as read_hidr,
)
from novomodelo_bridge.decomp.converters.hydro.entity import (
    unit_group_buses as unit_group_buses,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    _stored_energy_productivity_mw_per_m3s as _stored_energy_productivity_mw_per_m3s,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    convert_energy_productivity as convert_energy_productivity,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    convert_hydro_energy_productivity as convert_hydro_energy_productivity,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    convert_production_models as convert_production_models,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    outage_stage_model as outage_stage_model,
)
from novomodelo_bridge.decomp.converters.hydro.productivity import (
    stored_energy_productivity_at_storage as stored_energy_productivity_at_storage,
)
from novomodelo_bridge.decomp.converters.hydro.turbine_limit import (
    TurbineLimits as TurbineLimits,
)
from novomodelo_bridge.decomp.converters.hydro.turbine_limit import (
    compute_turbine_limits as compute_turbine_limits,
)
from novomodelo_bridge.decomp.converters.hydro.turbine_limit import (
    plant_turbine_limit_contributions as plant_turbine_limit_contributions,
)
from novomodelo_bridge.decomp.converters.hydro.turbine_limit import (
    tailrace_families as tailrace_families,
)
