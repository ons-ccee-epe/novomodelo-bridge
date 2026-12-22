"""AC-override ingestion, the per-stage-effective cadastro view, and its findings.

Thin facade — defines nothing itself; re-exports the public API from
:mod:`.stage_resolution`, :mod:`.overrides`, :mod:`.effective`, :mod:`.findings`,
:mod:`.stage_volume`.
"""

from __future__ import annotations

from novomodelo_bridge.decomp.converters.cadastro.effective import (
    EVAPORATION_MONTH_COLUMNS as EVAPORATION_MONTH_COLUMNS,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    CadastroResolutionReport as CadastroResolutionReport,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    EffectiveCadastro as EffectiveCadastro,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    StageLevelExclusion as StageLevelExclusion,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    base_polynomial as base_polynomial,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    build_effective_cadastro as build_effective_cadastro,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    effective_storage_range as effective_storage_range,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    is_reservoir as is_reservoir,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    storage_envelope as storage_envelope,
)
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    unregulated_runofriver_codes as unregulated_runofriver_codes,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    ALL_AC_CLASSES as ALL_AC_CLASSES,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    DEFERRED_AC_CLASSES as DEFERRED_AC_CLASSES,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    ac_overrides_deferred_diagnostic as ac_overrides_deferred_diagnostic,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    ac_register_table as ac_register_table,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    ac_registers_present as ac_registers_present,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    stage_level_findings as stage_level_findings,
)
from novomodelo_bridge.decomp.converters.cadastro.findings import (
    topology_varies_diagnostic as topology_varies_diagnostic,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    _SCALAR_AC_SPECS as _SCALAR_AC_SPECS,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    AC_REGISTER_BY_PARAM as AC_REGISTER_BY_PARAM,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    APPLIED_AC_CLASSES as APPLIED_AC_CLASSES,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    AcRegisters as AcRegisters,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    DiversionChannel as DiversionChannel,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    MachineSet as MachineSet,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    OutOfHorizon as OutOfHorizon,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    _forward_fill_series as _forward_fill_series,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    _read_machine_set_overrides as _read_machine_set_overrides,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    _read_polynomial_overrides as _read_polynomial_overrides,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    _read_scalar_overrides as _read_scalar_overrides,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    ac_frame as ac_frame,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_resolution import (
    resolve_effective_stage as resolve_effective_stage,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    COTA_TOLERANCE_M as COTA_TOLERANCE_M,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    StageVolume as StageVolume,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    StageVolumes as StageVolumes,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    declared_storage_range as declared_storage_range,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    monthly_reference_volumes as monthly_reference_volumes,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    plant_stage_volumes as plant_stage_volumes,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    resolve_stage_volume as resolve_stage_volume,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    stage_level_volumes as stage_level_volumes,
)
