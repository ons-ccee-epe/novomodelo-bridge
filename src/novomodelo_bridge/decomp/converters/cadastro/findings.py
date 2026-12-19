"""The ``AC`` register findings ``check decomp`` and ``convert decomp`` both raise."""

from __future__ import annotations

import inspect
from itertools import groupby
from typing import TYPE_CHECKING, NamedTuple, Protocol

from idecomp.decomp.modelos import dadger as _dadger_models

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    format_stage_ranges,
)
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.tolerances import floats_differ
from novomodelo_bridge.decomp.converters.cadastro.effective import (
    effective_storage_range,
)
from novomodelo_bridge.decomp.converters.cadastro.overrides import (
    APPLIED_AC_CLASSES,
    AcRegisters,
    ac_frame,
)
from novomodelo_bridge.decomp.converters.cadastro.stage_volume import (
    COTA_TOLERANCE_M,
    StageVolume,
    plant_stage_volumes,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from novomodelo_bridge.decomp.converters.cadastro.effective import (
        EffectiveCadastro,
    )

_CATEGORY = "Cadastro overrides"

#: Every idecomp ``AC`` register class, discovered by reflection so a register
#: a later idecomp release adds lands in :data:`DEFERRED_AC_CLASSES` with no
#: edit here.
ALL_AC_CLASSES: frozenset[type] = frozenset(
    obj
    for name, obj in vars(_dadger_models).items()
    if name.startswith("AC") and inspect.isclass(obj)
)

#: The ``AC`` registers the conversion does not read.
DEFERRED_AC_CLASSES: frozenset[type] = ALL_AC_CLASSES - APPLIED_AC_CLASSES


def ac_registers_present(dadger: AcRegisters, classes: Iterable[type]) -> list[type]:
    """The *classes* with at least one row in *dadger*, name-sorted."""
    present = [
        cls
        for cls in classes
        if (frame := ac_frame(dadger, cls)) is not None and not frame.empty
    ]
    return sorted(present, key=lambda cls: cls.__name__)


def ac_register_table(classes: Sequence[type]) -> DiagnosticTable:
    """One row per ``AC`` register, named as the manual writes it."""
    return DiagnosticTable(
        columns=["AC register"],
        rows=[[cls.__name__.removeprefix("AC")] for cls in classes],
    )


def ac_overrides_deferred_diagnostic(dadger: AcRegisters) -> Diagnostic | None:
    """The ``decomp-ac-overrides-deferred`` WARNING, or ``None`` when *dadger*
    declares no register of :data:`DEFERRED_AC_CLASSES`."""
    present = ac_registers_present(dadger, DEFERRED_AC_CLASSES)
    if not present:
        return None
    return Diagnostic(
        code="decomp-ac-overrides-deferred",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"AC registers not converted ({len(present)})",
        summary=(
            "The deck declares the listed AC registers, which the conversion "
            "does not read. The case keeps the hidr.dat value of each field "
            "they change, so its results can differ from DECOMP's."
        ),
        table=ac_register_table(present),
    )


def topology_varies_diagnostic(effective: EffectiveCadastro) -> Diagnostic | None:
    """The ``decomp-ac-topology-varies`` WARNING, or ``None`` when no ``AC
    NUMJUS``, ``NUMPOS`` or ``JUSENA`` register changes value between stages.

    The case carries one cascade for the whole horizon, so every cascade walk
    reads these registers at the first stage.
    """
    registers: tuple[tuple[str, Mapping[int, Sequence[int | None]]], ...] = (
        ("AC NUMJUS", effective.downstream_links),
        ("AC NUMPOS", effective.inflow_gauges),
        ("AC JUSENA", effective.energy_links),
    )
    rows: list[list[object]] = []
    for register, series_by_code in registers:
        for code in sorted(series_by_code):
            series = series_by_code[code]
            changed = [
                stage for stage, value in enumerate(series) if value != series[0]
            ]
            if not changed:
                continue
            name = (
                str(effective.base.loc[code, "nome_usina"]).strip()
                if code in effective.base.index
                else ""
            )
            used = "none" if series[0] is None else series[0]
            rows.append([code, name, register, used, format_stage_ranges(changed)])
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-topology-varies",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"Cascade registers that change between stages ({len(rows)})",
        summary=(
            "The listed AC registers take a different value on later stages, "
            "but the converted case has one cascade for the whole horizon and "
            "uses the first stage's value throughout, so on the listed stages "
            "the water, inflow or stored-energy routing differs from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Register", "Used", "Differs on stages"],
            rows=rows,
            justify=["right", "left", "left", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
    )


def dated_cota_stage_volumes(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> dict[int, tuple[StageVolume, ...]]:
    """:func:`plant_stage_volumes` of each converted plant in
    ``effective.dated_cota_codes``, by ascending code; a plant outside
    *hydro_codes* is not converted, so it has none.

    Raises:
        ValueError: a stage's ``COTVOL`` cota is not finite.
    """
    return {
        code: plant_stage_volumes(effective, code)
        for code in sorted(effective.dated_cota_codes & set(hydro_codes))
    }


def cotvol_outside_curve_diagnostic(
    effective: EffectiveCadastro, stage_volumes: Mapping[int, Sequence[StageVolume]]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-outside-curve`` WARNING, or ``None`` when no
    stage of *stage_volumes* has a ``clamped_side``."""
    names = effective.plant_names()
    groups: dict[tuple[int, str, float], tuple[StageVolume, list[int]]] = {}
    for code in sorted(stage_volumes):
        for stage, volume in enumerate(stage_volumes[code]):
            if volume.clamped_side is None:
                continue
            key = (code, volume.clamped_side, round(volume.cotvol_cota_m, 3))
            groups.setdefault(key, (volume, []))[1].append(stage)
    if not groups:
        return None
    rows: list[list[object]] = [
        [
            code,
            names[code],
            side,
            level,
            round(volume.forebay_cota_m, 3),
            round(abs(volume.forebay_cota_m - volume.cotvol_cota_m), 3),
            format_stage_ranges(stages),
        ]
        for (code, side, level), (volume, stages) in groups.items()
    ]
    return Diagnostic(
        code="decomp-ac-cotvol-outside-curve",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"AC COTVOL levels outside the cadastro curve ({len(rows)})",
        summary=(
            "On the listed stages the deck's AC COTVOL level lies outside the "
            "hidr.dat volume-cota curve of the plant. The conversion holds the "
            "plant at the volume at that end of the curve, so the head its FPHA "
            "reads differs from DECOMP's by the listed gap."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Side",
                "AC COTVOL level (m)",
                "Curve end (m)",
                "Gap (m)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "left", "right", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Check the AC COTVOL level of each listed plant and stage in "
            "dadger.rvN against the plant's hidr.dat volume-cota curve."
        ),
    )


def cotvol_level_conference_diagnostic(
    effective: EffectiveCadastro, stage_volumes: Mapping[int, Sequence[StageVolume]]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-level-conference`` INFO, or ``None`` when no
    stage of *stage_volumes* has a ``conference_delta_m`` beyond
    :data:`COTA_TOLERANCE_M`."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        gaps = {
            stage: abs(volume.conference_delta_m)
            for stage, volume in enumerate(stage_volumes[code])
            if volume.conference_delta_m is not None
            and abs(volume.conference_delta_m) > COTA_TOLERANCE_M
        }
        if gaps:
            rows.append(
                [
                    code,
                    names[code],
                    round(max(gaps.values()), 3),
                    format_stage_ranges(gaps),
                ]
            )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-cotvol-level-conference",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"AC VOLMIN/VOLMAX levels apart from AC COTVOL ({len(rows)})",
        summary=(
            "The listed plants declare one storage level with AC VOLMIN equal "
            "to AC VOLMAX whose hidr.dat cota differs from the AC COTVOL level "
            f"by more than {COTA_TOLERANCE_M:g} m on the listed stages. The "
            "conversion follows the AC COTVOL level, as DECOMP does, so the AC "
            "VOLMIN/VOLMAX level changes nothing."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Max gap (m)", "Stages"],
            rows=rows,
            justify=["right", "left", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Set AC VOLMIN and VOLMAX of each listed plant in dadger.rvN to the "
            "volume at its AC COTVOL level."
        ),
    )


#: The user text of each cause in ``EffectiveCadastro.dated_cota_excluded``;
#: indexed, never ``.get``, so a cause without text raises ``KeyError``
#: instead of reaching the user raw.
_EXCLUSION_CAUSES: dict[str, str] = {
    "degenerate cadastro range": "hidr.dat minimum volume not below its maximum",
    "missing reference volume": "no hidr.dat reference volume",
    "reference volume outside the cadastro range": (
        "hidr.dat reference volume outside its storage range"
    ),
}


def _excluded_rows(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> list[tuple[int, str, str, list[int]]]:
    """``(code, name, cause, stages)`` of each converted plant in
    ``effective.dated_cota_excluded``, by ascending code; *stages* are those
    whose ``COTVOL`` polynomial differs from stage 0's."""
    names = effective.plant_names()
    rows: list[tuple[int, str, str, list[int]]] = []
    for code in sorted(effective.dated_cota_excluded.keys() & set(hydro_codes)):
        first = effective.cota_polynomial(code, 0)
        changed = [
            stage
            for stage in range(1, effective.n_stages)
            if effective.cota_polynomial(code, stage) != first
        ]
        cause = _EXCLUSION_CAUSES[effective.dated_cota_excluded[code]]
        rows.append((code, names[code], cause, changed))
    return rows


def cotvol_not_followed_diagnostic(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-not-followed`` WARNING, or ``None`` when no
    converted plant of ``effective.dated_cota_excluded`` has a ``COTVOL``
    level that changes between stages."""
    rows: list[list[object]] = [
        [code, name, cause, format_stage_ranges(changed)]
        for code, name, cause, changed in _excluded_rows(effective, hydro_codes)
        if changed
    ]
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-cotvol-not-followed",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"Dated AC COTVOL levels the conversion does not follow ({len(rows)})",
        summary=(
            "The listed plants carry a dated AC COTVOL whose level changes "
            "between stages, but their hidr.dat storage range fails a condition "
            "the conversion needs to follow the level stage by stage, as given "
            "in Cause. The case writes one volume-cota curve, from the first "
            "stage's level, so on the listed stages the head the FPHA reads "
            "differs from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Cause", "Differs on stages"],
            rows=rows,
            justify=["right", "left", "left", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Check the hidr.dat minimum, maximum and reference volumes of each "
            "listed plant, or its AC COTVOL register in dadger.rvN."
        ),
    )


def cotvol_fixed_level_diagnostic(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-fixed-level`` INFO, or ``None`` when no
    converted plant of ``effective.dated_cota_excluded`` has the same
    ``COTVOL`` level on every stage."""
    rows: list[list[object]] = [
        [code, name, cause]
        for code, name, cause, changed in _excluded_rows(effective, hydro_codes)
        if not changed
    ]
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-cotvol-fixed-level",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Dated AC COTVOL levels read as one fixed level ({len(rows)})",
        summary=(
            "The listed plants carry a dated AC COTVOL with the same level on "
            "every stage, and their hidr.dat storage range fails a condition "
            "the conversion needs to follow the level stage by stage, as given "
            "in Cause. The case reads that one level on every stage, as DECOMP "
            "does."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Cause"],
            rows=rows,
            justify=["right", "left", "left"],
        ),
    )


def cotvol_held_levels_diagnostic(
    effective: EffectiveCadastro, stage_volumes: Mapping[int, Sequence[StageVolume]]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-held-levels`` INFO, one row per run of
    consecutive stages of a plant at the same level and volume, or ``None``
    when *stage_volumes* is empty."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        runs = groupby(
            enumerate(stage_volumes[code]),
            key=lambda item: (
                round(item[1].cotvol_cota_m, 3),
                round(item[1].fitting_volume_hm3, 3),
            ),
        )
        rows.extend(
            [code, names[code], level, volume, format_stage_ranges(s for s, _ in run)]
            for (level, volume), run in runs
        )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-cotvol-held-levels",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Plants held at their dated AC COTVOL level ({len(rows)})",
        summary=(
            "The listed plants carry a dated AC COTVOL. On each listed stage the "
            "case fits the FPHA at the volume where the hidr.dat volume-cota "
            "curve reaches the AC COTVOL level, and holds the storage at the "
            "hidr.dat reference volume, as DECOMP does."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "AC COTVOL level (m)",
                "Volume at level (hm³)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        notes=[
            "The storage stays at the reference volume on every stage, so the "
            "case does not check that the reservoir can move from one level to "
            "the next.",
            "A plant that evaporates reads one evaporation area per month, at "
            "the mean of the volumes of the stages that start in that month "
            "weighted by their hours, where DECOMP reads each stage's own level.",
            "On a stage whose AC COTVOL level lies outside the curve, the "
            "evaporation area is the one at the end of the curve.",
            "The stored energy novomodelo reports for these plants counts their "
            "storage above the hidr.dat minimum volume, which DECOMP does not "
            "count.",
        ],
    )


def dated_cota_findings(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> list[Diagnostic]:
    """The findings on the converted plants with a dated ``AC COTVOL``, in a
    fixed order; those on ``effective.dated_cota_codes`` share one
    :func:`dated_cota_stage_volumes` pass.

    Raises:
        ValueError: a stage's ``COTVOL`` cota is not finite.
    """
    stage_volumes = dated_cota_stage_volumes(effective, hydro_codes)
    findings = (
        cotvol_outside_curve_diagnostic(effective, stage_volumes),
        cotvol_level_conference_diagnostic(effective, stage_volumes),
        cotvol_not_followed_diagnostic(effective, hydro_codes),
        cotvol_fixed_level_diagnostic(effective, hydro_codes),
        cotvol_held_levels_diagnostic(effective, stage_volumes),
    )
    return [finding for finding in findings if finding is not None]


class RtRegisters(Protocol):
    def rt(self, *, df: bool) -> object: ...


def retired_sills(dadger: RtRegisters) -> frozenset[str]:
    """The sill mnemonics the deck's ``RT`` registers remove, upper-cased.

    ``RT`` names no plant: a ``CRISTA`` or ``DESVIO`` removes that sill on
    every plant of the deck.
    """
    rt = as_frame(dadger.rt(df=True))
    if rt is None or "restricao" not in rt.columns:
        return frozenset()
    return frozenset(str(mnemonic).strip().upper() for mnemonic in rt["restricao"])


class _Sill(NamedTuple):
    """A storage sill DECOMP tests outside the LP."""

    label: str
    threshold_column: str
    rt_mnemonic: str
    needs_channel: bool


_SILLS: tuple[_Sill, ...] = (
    _Sill("spillway", "volume_vertedouro", "CRISTA", needs_channel=False),
    _Sill("diversion", "volume_desvio", "DESVIO", needs_channel=True),
)


def sill_exposure_diagnostic(
    effective: EffectiveCadastro,
    initial_volumes: Mapping[int, float],
    *,
    operated_codes: Collection[int],
    retired: Collection[str],
) -> Diagnostic | None:
    """The ``decomp-spill-sill-not-modeled`` WARNING, or ``None`` when no
    operated plant whose storage can move on a stage starts below a sill in
    force there.

    Args:
        initial_volumes: ``{code: initial storage}`` in hm³.
        retired: the :func:`retired_sills` of the deck.
    """
    names = effective.plant_names()
    sills = [sill for sill in _SILLS if sill.rt_mnemonic not in retired]
    groups: dict[tuple[int, str, float], list[int]] = {}
    for code in sorted(set(operated_codes) & initial_volumes.keys()):
        initial = initial_volumes[code]
        for stage in range(effective.n_stages):
            lo, hi = effective_storage_range(effective, code, stage)
            if not (lo < hi and floats_differ(hi, lo)):
                continue
            for sill in sills:
                if sill.needs_channel and effective.diversion(code, stage) is None:
                    continue
                threshold = effective.value(code, sill.threshold_column, stage)
                if (
                    0 < threshold
                    and initial < threshold
                    and floats_differ(initial, threshold)
                ):
                    key = (code, sill.label, round(threshold, 2))
                    groups.setdefault(key, []).append(stage)
    if not groups:
        return None
    rows: list[list[object]] = [
        [
            code,
            names[code],
            label,
            threshold,
            round(initial_volumes[code], 2),
            format_stage_ranges(stages),
        ]
        for (code, label, threshold), stages in groups.items()
    ]
    return Diagnostic(
        code="decomp-spill-sill-not-modeled",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"Initial storage below a spillway or diversion sill ({len(rows)})",
        summary=(
            "On the listed stages the listed plants start below the storage at "
            "which hidr.dat, or an AC VSVERT or VMDESV register, opens their "
            "spillway or diversion channel. DECOMP blocks spillage or diversion "
            "below that sill; the case does not model the sill and lets the "
            "plants spill or divert at any storage, so their results on these "
            "stages can differ from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Sill",
                "Sill volume (hm³)",
                "Initial storage (hm³)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "left", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        notes=[
            "A plant whose storage the case holds at one value, such as a "
            "run-of-river plant at its reference volume, is not listed.",
            "DECOMP tests the storage before turbining and spilling on each "
            "stage, so the sill may not act on every listed stage.",
            *(
                f"The deck's RT {sill.rt_mnemonic} register removes the "
                f"{sill.label} sill, so no {sill.label} row is listed."
                for sill in _SILLS
                if sill.rt_mnemonic in retired
            ),
        ],
    )
