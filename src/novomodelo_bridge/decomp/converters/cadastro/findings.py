"""The ``AC`` register findings ``check decomp`` and ``convert decomp`` both raise."""

from __future__ import annotations

import inspect
from itertools import groupby
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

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
    _ac_level_hm3,
    effective_storage_range,
    is_reservoir,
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


def stage_level_volumes(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> dict[int, tuple[StageVolume | None, ...]]:
    """:func:`plant_stage_volumes` of each converted plant in
    ``effective.stage_level_codes``, by ascending code; a plant outside
    *hydro_codes* is not converted, so it has none.

    Raises:
        FieldParseError: a plant's prolonged ``hidr.dat`` polynomial never
            reaches a stage's ``COTVOL`` cota, stops short of a stage's ``AC``
            level, or stops rising before a stage volume past the range.
        ValueError: a stage's ``COTVOL`` cota or ``AC`` level is not finite,
            or two stage points share a volume at different cotas.
    """
    return {
        code: plant_stage_volumes(effective, code)
        for code in sorted(effective.stage_level_codes & set(hydro_codes))
    }


def ac_point_out_of_order_diagnostic(
    effective: EffectiveCadastro,
    stage_volumes: Mapping[int, Sequence[StageVolume | None]],
) -> Diagnostic | None:
    """The ``decomp-ac-level-out-of-order`` WARNING, one row per run of
    consecutive stages of a plant whose ``AC`` point :func:`plant_stage_volumes`
    refused (``ac_point_out_of_order``) at the same ``COTVOL`` cota, ``AC
    VOLMIN`` level and fitting volume, or ``None`` when it refused none.

    The ``AC VOLMIN`` level comes from :meth:`EffectiveCadastro.value`: a
    refused stage's ``fitting_volume_hm3`` is the polynomial's volume, not the
    level."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        runs = groupby(
            enumerate(stage_volumes[code]),
            key=lambda item: (
                (
                    round(item[1].cotvol_cota_m, 3),
                    round(effective.value(code, "volume_minimo", item[0]), 3),
                    round(item[1].fitting_volume_hm3, 3),
                )
                if item[1] is not None
                and item[1].ac_point_out_of_order
                and item[1].cotvol_cota_m is not None
                else None
            ),
        )
        rows.extend(
            [code, names[code], *point, format_stage_ranges(s for s, _ in run)]
            for point, run in runs
            if point is not None
        )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-level-out-of-order",
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"AC levels left out of the volume-cota curve ({len(rows)})",
        summary=(
            "On the listed stages the listed plants declare AC VOLMIN equal to "
            "AC VOLMAX and an AC COTVOL whose point would break the ascending "
            "order of the volume-cota or cota-area curve the case writes in "
            "system/hydro_geometry.parquet. The case leaves the point out and "
            "fits the FPHA at the volume where the hidr.dat polynomial reaches "
            "the AC COTVOL level, not at the AC VOLMIN level, so it fits the "
            "FPHA at a different volume than DECOMP does."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "AC COTVOL level (m)",
                "AC VOLMIN/VOLMAX level (hm³)",
                "Volume used (hm³)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Check AC VOLMIN, VOLMAX and COTVOL of each listed plant in "
            "dadger.rvN against its hidr.dat volume-cota curve."
        ),
    )


def cotvol_level_conference_diagnostic(
    effective: EffectiveCadastro,
    stage_volumes: Mapping[int, Sequence[StageVolume | None]],
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-level-conference`` WARNING, or ``None`` when no
    stage of *stage_volumes* has a ``conference_delta_m`` beyond
    :data:`COTA_TOLERANCE_M`. A stage whose ``AC`` point
    :func:`plant_stage_volumes` refused (``ac_point_out_of_order``) is in no
    row."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        gaps = {
            stage: abs(volume.conference_delta_m)
            for stage, volume in enumerate(stage_volumes[code])
            if volume is not None
            and volume.conference_delta_m is not None
            and abs(volume.conference_delta_m) > COTA_TOLERANCE_M
            and not volume.ac_point_out_of_order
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
        severity=Severity.WARNING,
        category=_CATEGORY,
        title=f"AC VOLMIN/VOLMAX levels apart from AC COTVOL ({len(rows)})",
        summary=(
            "On the listed stages the listed plants declare AC VOLMIN equal to "
            "AC VOLMAX at a level whose hidr.dat cota differs from the AC COTVOL "
            f"level by more than {COTA_TOLERANCE_M:g} m. The case writes the "
            "point at the AC VOLMIN level and the AC COTVOL cota into the "
            "volume-cota curve of system/hydro_geometry.parquet and fits the "
            "FPHA there, so near that volume the curve leaves the hidr.dat "
            "polynomial by up to the Max gap, and the cota the case reads "
            "between levels can differ from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Max gap (m)", "Stages"],
            rows=rows,
            justify=["right", "left", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Set AC VOLMIN and VOLMAX of each listed plant in dadger.rvN to the "
            "volume at its AC COTVOL level, or its AC COTVOL to the hidr.dat "
            "cota at its AC VOLMIN level."
        ),
    )


#: The user text of each cause in ``EffectiveCadastro.stage_level_excluded``;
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
    ``effective.stage_level_excluded``, by ascending code; *stages* are those
    from 1 on whose ``COTVOL`` polynomial or :func:`_ac_level_hm3` level
    differs from stage 0's. A stage with a level and one without differ; two
    levels differ past :func:`floats_differ`."""
    names = effective.plant_names()
    rows: list[tuple[int, str, str, list[int]]] = []
    for code in sorted(effective.stage_level_excluded.keys() & set(hydro_codes)):
        volume_minimo = effective.stage_varying.get((code, "volume_minimo"))
        volume_maximo = effective.stage_varying.get((code, "volume_maximo"))
        first_polynomial = effective.cota_polynomial(code, 0)
        first_level = _ac_level_hm3(volume_minimo, volume_maximo, 0)
        changed: list[int] = []
        for stage in range(1, effective.n_stages):
            level = _ac_level_hm3(volume_minimo, volume_maximo, stage)
            if (
                effective.cota_polynomial(code, stage) != first_polynomial
                or (level is None) != (first_level is None)
                or (
                    level is not None
                    and first_level is not None
                    and floats_differ(level, first_level)
                )
            ):
                changed.append(stage)
        cause = _EXCLUSION_CAUSES[effective.stage_level_excluded[code]]
        rows.append((code, names[code], cause, changed))
    return rows


def cotvol_not_followed_diagnostic(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-not-followed`` WARNING, or ``None`` when no
    converted plant of ``effective.stage_level_excluded`` has an ``AC`` level
    that changes between stages, as :func:`_excluded_rows` compares them."""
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
        title=f"AC levels the conversion does not follow ({len(rows)})",
        summary=(
            "The listed plants carry an AC COTVOL, or an AC VOLMIN equal to AC "
            "VOLMAX, that fixes their level, and that level changes between "
            "stages, but their hidr.dat data fails the condition given in "
            "Cause, which the conversion needs to follow the level stage by "
            "stage. The case reads one volume-cota curve, the first stage's, "
            "and fits the FPHA over each plant's storage range, so on the "
            "listed stages the cota the FPHA reads differs from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Cause", "Differs on stages"],
            rows=rows,
            justify=["right", "left", "left", "left"],
            caption="Stage ids are 0-based.",
        ),
        remediation=(
            "Check the hidr.dat minimum, maximum and reference volumes of each "
            "listed plant, or its AC COTVOL, VOLMIN and VOLMAX registers in "
            "dadger.rvN."
        ),
    )


def cotvol_fixed_level_diagnostic(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-fixed-level`` INFO, or ``None`` when no
    converted plant of ``effective.stage_level_excluded`` has the same ``AC``
    level on every stage, as :func:`_excluded_rows` compares them."""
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
        title=f"AC levels read as one fixed level ({len(rows)})",
        summary=(
            "The listed plants carry an AC COTVOL, or an AC VOLMIN equal to AC "
            "VOLMAX, that fixes their level, and that level is the same on "
            "every stage, but their hidr.dat data fails the condition given in "
            "Cause, which the conversion needs to follow the level stage by "
            "stage. The case reads that level on every stage, as DECOMP does."
        ),
        table=DiagnosticTable(
            columns=["Code", "Name", "Cause"],
            rows=rows,
            justify=["right", "left", "left"],
        ),
    )


def _held_storage(effective: EffectiveCadastro, code: int, stage: int) -> float | str:
    """Plant *code*'s held storage on *stage*, as
    :func:`cotvol_held_levels_diagnostic` lists it."""
    lo, hi = effective_storage_range(effective, code, stage)
    return "not held" if floats_differ(lo, hi) else round(lo, 3)


def cotvol_held_levels_diagnostic(
    effective: EffectiveCadastro,
    stage_volumes: Mapping[int, Sequence[StageVolume | None]],
) -> Diagnostic | None:
    """The ``decomp-ac-cotvol-held-levels`` INFO, one row per run of
    consecutive stages of a plant at the same level, volume and held storage,
    or ``None`` when *stage_volumes* holds no :class:`StageVolume`. A ``None``
    stage is in no row.

    The held storage, in hm³, is the one value of the stage's
    :func:`effective_storage_range` (a run-of-river plant's reference volume,
    a reservoir's ``AC VOLMIN = VOLMAX`` level), or ``"not held"`` where that
    range is open (a reservoir's stage with only ``COTVOL``)."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        runs = groupby(
            enumerate(stage_volumes[code]),
            key=lambda item: (
                None
                if item[1] is None
                else (
                    round(item[1].forebay_cota_m, 3),
                    round(item[1].fitting_volume_hm3, 3),
                    _held_storage(effective, code, item[0]),
                )
            ),
        )
        rows.extend(
            [code, names[code], *held, format_stage_ranges(s for s, _ in run)]
            for held, run in runs
            if held is not None
        )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-cotvol-held-levels",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Forebay levels set by the AC registers ({len(rows)})",
        summary=(
            "On the listed stages the AC COTVOL, an AC VOLMIN equal to AC "
            "VOLMAX, or both, set the level of the listed plants; on a "
            "run-of-river plant with neither on a stage, the hidr.dat reference "
            "volume sets it. The case reads the listed level at the listed "
            "volume in system/hydro_geometry.parquet, fits the FPHA there and, "
            "where the table gives a Storage held at volume, keeps the storage "
            "there, as DECOMP does."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Level (m)",
                "Volume (hm³)",
                "Storage held at (hm³)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
        notes=[
            "Where the AC registers hold a reservoir at a level that changes "
            "between stages, the case holds the storage at each level and does "
            "not check that the reservoir can move from one level to the next.",
            "A plant that evaporates reads one evaporation area per month, at "
            "the mean of the volumes of the stages that start in that month "
            "weighted by their hours, where DECOMP reads each stage's own level.",
            "The stored energy novomodelo reports for a run-of-river plant "
            "counts its storage above the minimum of the range system/hydros.json "
            "declares, which DECOMP does not count; for a reservoir whose AC "
            "VOLMIN = VOLMAX level changes between stages, it counts the "
            "storage between the lowest and the highest level.",
        ],
    )


def level_without_cotvol_diagnostic(
    effective: EffectiveCadastro,
    stage_volumes: Mapping[int, Sequence[StageVolume | None]],
) -> Diagnostic | None:
    """The ``decomp-ac-level-without-cotvol`` INFO, one row per run of
    consecutive ``"level"`` stages of a plant at the same level and forebay
    cota, or ``None`` when it lists none. A run-of-river
    plant's stage whose level is its :func:`effective_storage_range` floor is
    in no row: the ``"reference"`` rule reads the same point there."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        reservoir = is_reservoir(effective, code)
        runs = groupby(
            enumerate(stage_volumes[code]),
            key=lambda item: (
                (
                    round(item[1].fitting_volume_hm3, 3),
                    round(item[1].forebay_cota_m, 3),
                )
                if item[1] is not None
                and item[1].rule == "level"
                and (
                    reservoir
                    or floats_differ(
                        item[1].fitting_volume_hm3,
                        effective_storage_range(effective, code, item[0])[0],
                    )
                )
                else None
            ),
        )
        rows.extend(
            [code, names[code], *level, format_stage_ranges(s for s, _ in run)]
            for level, run in runs
            if level is not None
        )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-level-without-cotvol",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"AC VOLMIN/VOLMAX levels without an AC COTVOL ({len(rows)})",
        summary=(
            "On the listed stages the listed plants declare AC VOLMIN equal to "
            "AC VOLMAX and no AC COTVOL. The case reads the level the hidr.dat "
            "volume-cota polynomial gives at that volume and fits the FPHA "
            "there. DECOMP may change the level only through an AC COTVOL and "
            "keep the hidr.dat level without one, which no deck has confirmed; "
            "where it does, the cota the FPHA reads differs from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "AC VOLMIN/VOLMAX level (hm³)",
                "Level read (m)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
    )


#: The ``Side`` text and the ``hidr.dat`` range-end column of each
#: ``StageVolume.extended_side``.
_EXTENDED_SIDES: dict[Literal["below", "above"], tuple[str, str]] = {
    "below": ("below minimum", "volume_minimo"),
    "above": ("above maximum", "volume_maximo"),
}


def curve_extended_diagnostic(
    effective: EffectiveCadastro,
    stage_volumes: Mapping[int, Sequence[StageVolume | None]],
) -> Diagnostic | None:
    """The ``decomp-ac-curve-extended`` INFO, one row per run of consecutive
    stages of a plant past the same side of its storage range at the same
    level and volume, or ``None`` when no stage lies past it.

    The range end is the ``hidr.dat`` one ``extended_side`` is measured
    against, never the wider :func:`declared_storage_range`."""
    names = effective.plant_names()
    rows: list[list[object]] = []
    for code in sorted(stage_volumes):
        runs = groupby(
            enumerate(stage_volumes[code]),
            key=lambda item: (
                (
                    item[1].extended_side,
                    round(item[1].forebay_cota_m, 3),
                    round(item[1].fitting_volume_hm3, 3),
                )
                if item[1] is not None and item[1].extended_side is not None
                else None
            ),
        )
        for extended, run in runs:
            if extended is None:
                continue
            side, level, volume = extended
            text, range_end_column = _EXTENDED_SIDES[side]
            range_end = round(float(effective.base.loc[code, range_end_column]), 3)
            rows.append(
                [
                    code,
                    names[code],
                    text,
                    level,
                    volume,
                    range_end,
                    format_stage_ranges(s for s, _ in run),
                ]
            )
    if not rows:
        return None
    return Diagnostic(
        code="decomp-ac-curve-extended",
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"Volume-cota curves prolonged past the hidr.dat range ({len(rows)})",
        summary=(
            "On the listed stages the level of the listed plants lies past their "
            "hidr.dat storage range. The case prolongs the hidr.dat volume-cota "
            "polynomial in system/hydro_geometry.parquet to the listed volume "
            "and declares in system/hydros.json a storage range that reaches "
            "it, so it reads the polynomial there as DECOMP does."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Side",
                "Level (m)",
                "Volume (hm³)",
                "Range end (hm³)",
                "Stages",
            ],
            rows=rows,
            justify=["right", "left", "left", "right", "right", "right", "left"],
            caption="Stage ids are 0-based.",
        ),
    )


def stage_level_findings(
    effective: EffectiveCadastro, hydro_codes: Collection[int]
) -> list[Diagnostic]:
    """The findings on the converted plants whose ``AC`` registers set their
    level, in this order: :func:`ac_point_out_of_order_diagnostic`,
    :func:`cotvol_level_conference_diagnostic`,
    :func:`cotvol_not_followed_diagnostic`,
    :func:`cotvol_fixed_level_diagnostic`,
    :func:`cotvol_held_levels_diagnostic`,
    :func:`level_without_cotvol_diagnostic`,
    :func:`curve_extended_diagnostic`; those on
    ``effective.stage_level_codes`` share one :func:`stage_level_volumes` pass.

    Raises:
        FieldParseError: a plant's prolonged ``hidr.dat`` polynomial never
            reaches a stage's ``COTVOL`` cota, stops short of a stage's ``AC``
            level, or stops rising before a stage volume past the range.
        ValueError: a stage's ``COTVOL`` cota or ``AC`` level is not finite,
            or two stage points share a volume at different cotas.
    """
    stage_volumes = stage_level_volumes(effective, hydro_codes)
    findings = (
        ac_point_out_of_order_diagnostic(effective, stage_volumes),
        cotvol_level_conference_diagnostic(effective, stage_volumes),
        cotvol_not_followed_diagnostic(effective, hydro_codes),
        cotvol_fixed_level_diagnostic(effective, hydro_codes),
        cotvol_held_levels_diagnostic(effective, stage_volumes),
        level_without_cotvol_diagnostic(effective, stage_volumes),
        curve_extended_diagnostic(effective, stage_volumes),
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
