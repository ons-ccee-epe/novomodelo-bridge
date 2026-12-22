"""FPHA (hydro production function) conversion for DECOMP-like decks.

novomodelo evaluates reservoir generation with a *computed* FPHA: given the plant
geometry (a volume→height→area VHA curve), the tailrace curve families, the
specific productivity ``ρ_esp`` and turbine efficiency, and a volume fitting
window, novomodelo fits the production-function hyperplanes itself. This module
builds the DECOMP-side inputs, mirroring :mod:`novomodelo_bridge.newave.converters.hydro`
and :mod:`novomodelo_bridge.newave.converters.tailrace` on the source-model side and reusing
their shared core (:func:`~novomodelo_bridge.core.tailrace.build_tailrace_table`).

Eligibility mirrors the source-model rule: a plant with a non-degenerate
volume→cota polynomial (the forebay curve), a positive ``ρ_esp``, and a positive
``AC``-adjusted rated turbined flow and power. Ineligible plants keep the
constant-productivity path.

**Fitting window.** Each stage is fit over the source model's volume window
(:class:`VolumeWindowRule`): a band around the plant's ``UH`` initial volume,
set by the ``FP`` records, clamped to the stage's storage range, and a single
volume for a run-of-river plant. A plant of
:attr:`~novomodelo_bridge.decomp.converters.cadastro.EffectiveCadastro.stage_level_codes`
is fit instead at the single volume of each stage that has one
(:func:`~novomodelo_bridge.decomp.converters.cadastro.stage_level_volumes`),
as the source model's planes for it carry no volume term.
:func:`convert_hydro_geometry` samples the whole storage envelope, or, for such
a plant, the base cadastro range prolonged out to its stage points, which holds
every stage's window, since novomodelo clamps the window to the geometry
table. Below the window novomodelo's planes are
negative at zero turbined flow and force a minimum flow, as the source model's
do.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    counted,
    emit,
    format_stage_ranges,
)
from novomodelo_bridge.core.hydro_geometry import (
    VHA_CURVE_POINTS,
    AreaDip,
    area_dips_diagnostic,
    cover_storage_range,
    declared_storage_ranges,
    hold_area_dips,
    sample_vha_curve,
)
from novomodelo_bridge.core.hydro_units import fpha_zero_capacity_diagnostic
from novomodelo_bridge.core.pandas_utils import as_float, as_frame, as_int
from novomodelo_bridge.core.productivity import fpha_spillage_fit_max_m3s
from novomodelo_bridge.core.tailrace import (
    build_tailrace_table,
    spill_outside_tailrace_diagnostic,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    base_polynomial,
    effective_storage_range,
    storage_envelope,
)
from novomodelo_bridge.decomp.converters.hydro.bounds import _rated_envelope
from novomodelo_bridge.decomp.converters.hydro.entity import initial_volume_percentages
from novomodelo_bridge.decomp.temporal import weekly_stage_count

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.converters.cadastro import (
        EffectiveCadastro,
        StageVolumes,
    )
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_LOG = logging.getLogger(__name__)

#: The source model's volume-window reduction and increase, in % of the stage's
#: useful volume, where no ``FP`` record sets them.
_WEEKLY_WINDOW_PCT = 20.0
_MONTHLY_WINDOW_PCT = 50.0

#: ``FP`` plant code of a record that applies to every plant.
_ALL_PLANTS = 999

#: The source model's defaults for the ``FP`` fields not converted, which are
#: also novomodelo's.
_UNCONVERTED_FP_DEFAULTS = {
    "tipo_entrada_janela_turbinamento": 0,
    "limite_inferior_janela_turbinamento": 0.0,
    "limite_superior_janela_turbinamento": 100.0,
    "numero_pontos_turbinamento": 5,
    "numero_pontos_volume": 5,
}

_GEOMETRY_SCHEMA = pa.schema(
    [
        pa.field("hydro_id", pa.int32(), nullable=False),
        pa.field("volume_hm3", pa.float64(), nullable=False),
        pa.field("height_m", pa.float64(), nullable=False),
        pa.field("area_km2", pa.float64(), nullable=False),
    ]
)


def read_polinjus(path: Path):
    """Read the ``polinjus`` tailrace-curve-family cadastro, or ``None``.

    Returns an ``idecomp.libs.UsinasHidreletricas`` (the same accessor surface
    the source model's ``Polinjus`` exposes) or ``None`` when the deck ships no
    ``polinjus`` file.
    """
    if not path.exists():
        return None
    from idecomp.libs import UsinasHidreletricas

    return UsinasHidreletricas.read(str(path))


def convert_tailrace_curves(case: DecompCase, id_map: DecompIdMap) -> pa.Table | None:
    """Build ``system/tailrace_curves.parquet`` from the ``polinjus`` families.

    Thin DECOMP wrapper over the shared
    :func:`~novomodelo_bridge.core.tailrace.build_tailrace_table` core — the
    ``polinjus`` object exposes the identical ``hidreletrica_curvajusante`` /
    ``…_polinomio_segmento`` frames the source-model side reads. ``None`` when
    the deck has no ``polinjus`` or no segment maps to a converted hydro.
    """
    polinjus = case.polinjus
    if polinjus is None:
        return None
    families = as_frame(polinjus.hidreletrica_curvajusante(df=True))
    segments = as_frame(polinjus.hidreletrica_curvajusante_polinomio_segmento(df=True))
    return build_tailrace_table(families, segments, id_map.hydro_id)


def _has_fpha_curve_inputs(effective: EffectiveCadastro, code: int) -> bool:
    coeffs = effective.cota_polynomial(code, 0)
    if all(c == 0.0 for c in coeffs):
        return False
    return effective.value(code, "produtibilidade_especifica", 0) > 0.0


def _has_rated_capacity(effective: EffectiveCadastro, code: int) -> bool:
    max_turbined, max_generation = _rated_envelope(
        effective.base.loc[code], code, effective
    )
    return max_turbined > 0.0 and max_generation > 0.0


def fpha_eligible_codes(effective: EffectiveCadastro, id_map: DecompIdMap) -> set[int]:
    """The operated plant codes emitted as ``model: "fpha"``; DECOMP fits no
    FPHA for a plant it does not operate.

    Single source of truth shared by the ``hydros.json`` generation model, the
    production-model doc, and the energy-productivity parquet exclusion, so the
    three agree on which plants are FPHA. A plant passing every check but
    rated capacity is reported through
    :func:`~novomodelo_bridge.core.hydro_units.fpha_zero_capacity_diagnostic`.
    """
    eligible: set[int] = set()
    zero_capacity: list[tuple[str, int, float, float]] = []
    for code in id_map.operated_hydro_codes:
        if code not in effective.base.index:
            continue
        if not _has_fpha_curve_inputs(effective, code):
            continue
        if _has_rated_capacity(effective, code):
            eligible.add(code)
        else:
            hreg = effective.base.loc[code]
            zero_capacity.append(
                (
                    str(hreg["nome_usina"]).strip(),
                    code,
                    *_rated_envelope(hreg, code, effective),
                )
            )
    if zero_capacity:
        emit(fpha_zero_capacity_diagnostic(zero_capacity), logger=_LOG)
    return eligible


@dataclass(frozen=True)
class _WindowDelta:
    """One side of a volume window: % of the stage's useful volume, or hm³."""

    value: float
    in_hm3: bool

    def hm3(self, useful_volume_hm3: float) -> float:
        if self.in_hm3:
            return self.value
        return self.value / 100.0 * useful_volume_hm3


@dataclass(frozen=True)
class _FpRecord:
    first_stage: int  # 0-based; the record applies from this stage on
    reduction: _WindowDelta | None
    increase: _WindowDelta | None


@dataclass(frozen=True)
class VolumeWindowRule:
    """The source model's FPHA volume window.

    At each stage the window is the plant's ``UH`` initial volume, taken as a
    percentage of that stage's useful volume, minus a reduction and plus an
    increase, clamped to the stage's storage range. Each delta resolves on its
    own: the plant's latest ``FP`` record up to the stage that sets it, else
    the latest such ``999`` record, else :data:`_WEEKLY_WINDOW_PCT` on a
    weekly stage and :data:`_MONTHLY_WINDOW_PCT` on a monthly one.
    """

    initial_pct: Mapping[int, float]
    weekly_stages: int
    records: Mapping[int, tuple[_FpRecord, ...]]

    @classmethod
    def from_fp(
        cls,
        fp: pd.DataFrame | None,
        initial_pct: Mapping[int, float],
        weekly_stages: int,
    ) -> VolumeWindowRule:
        """Build the rule from idecomp's ``Dadger.fp(df=True)`` frame.

        Raises:
            ValueError: for a record whose volume entry type is neither 0 nor 1,
                or whose reduction or increase is negative.
        """
        by_code: dict[int, list[_FpRecord]] = {}
        if fp is not None and not fp.empty:
            for row in fp.to_dict("records"):
                code, estagio = int(row["codigo_usina"]), int(row["estagio"])
                in_hm3 = _volume_entry_in_hm3(
                    row["tipo_entrada_janela_volume"], code, estagio
                )
                record = _FpRecord(
                    first_stage=estagio - 1,
                    reduction=_window_delta(
                        row["limite_inferior_janela_volume"], in_hm3, code, estagio
                    ),
                    increase=_window_delta(
                        row["limite_superior_janela_volume"], in_hm3, code, estagio
                    ),
                )
                by_code.setdefault(code, []).append(record)
        records = {
            code: tuple(sorted(rs, key=lambda r: r.first_stage))
            for code, rs in by_code.items()
        }
        return cls(initial_pct, weekly_stages, records)

    def fitting_window(
        self, effective: EffectiveCadastro, code: int, stage_index: int
    ) -> dict[str, float]:
        """Plant *code*'s volume ``fitting_window`` at *stage_index*, in hm³."""
        vmin, vmax = effective_storage_range(effective, code, stage_index)
        useful = vmax - vmin
        initial = min(max(vmin + self.initial_pct[code] / 100.0 * useful, vmin), vmax)
        default = _WindowDelta(
            _WEEKLY_WINDOW_PCT
            if stage_index < self.weekly_stages
            else _MONTHLY_WINDOW_PCT,
            in_hm3=False,
        )
        reduction = self._delta(code, stage_index, "reduction") or default
        increase = self._delta(code, stage_index, "increase") or default
        return {
            "volume_min_hm3": max(initial - reduction.hm3(useful), vmin),
            "volume_max_hm3": min(initial + increase.hm3(useful), vmax),
        }

    def _delta(self, code: int, stage_index: int, side: str) -> _WindowDelta | None:
        for owner in (code, _ALL_PLANTS):
            for record in reversed(self.records.get(owner, ())):
                delta = getattr(record, side)
                if record.first_stage <= stage_index and delta is not None:
                    return delta
        return None


def _volume_entry_in_hm3(flag: object, code: int, estagio: int) -> bool:
    # A blank I1 field reads as 0, as the source model reads it.
    entry = 0 if flag is None or pd.isna(flag) else as_int(flag)
    if entry not in (0, 1):
        raise ValueError(
            f"FP record of plant {code} at stage {estagio}: volume window entry "
            f"type {entry} is neither 0 (% of useful volume) nor 1 (hm3)"
        )
    return entry == 1


def _window_delta(
    value: object, in_hm3: bool, code: int, estagio: int
) -> _WindowDelta | None:
    if value is None or pd.isna(value):
        return None
    if as_float(value) < 0.0:
        raise ValueError(
            f"FP record of plant {code} at stage {estagio}: negative volume "
            f"window delta {value}"
        )
    return _WindowDelta(as_float(value), in_hm3)


class _FpRegisters(Protocol):
    def fp(self, *, df: bool) -> object: ...

    def uh(self, *, df: bool) -> object: ...


def volume_window_rule(
    dadger: _FpRegisters, calendar: Sequence[OperativeStage]
) -> VolumeWindowRule:
    """The deck's :class:`VolumeWindowRule`, from its ``FP`` and ``UH`` records;
    emits :func:`unconverted_fp_fields_diagnostic` when it applies."""
    fp = as_frame(dadger.fp(df=True))
    warning = unconverted_fp_fields_diagnostic(fp)
    if warning is not None:
        emit(warning, logger=_LOG)
    return VolumeWindowRule.from_fp(
        fp, initial_volume_percentages(dadger), weekly_stage_count(calendar)
    )


def unconverted_fp_fields_diagnostic(fp: pd.DataFrame | None) -> Diagnostic | None:
    """WARNING listing the ``FP`` records whose turbined-flow window or point
    counts differ from :data:`_UNCONVERTED_FP_DEFAULTS`, or ``None``."""
    if fp is None or fp.empty:
        return None
    flagged: list[list[object]] = []
    for row in fp.to_dict("records"):
        if any(
            not pd.isna(row.get(column)) and float(row[column]) != default
            for column, default in _UNCONVERTED_FP_DEFAULTS.items()
        ):
            code = int(row["codigo_usina"])
            plant = "all" if code == _ALL_PLANTS else code
            flagged.append([plant, int(row["estagio"]) - 1])
    if not flagged:
        return None
    return Diagnostic(
        code="decomp-fp-fit-fields-unconverted",
        severity=Severity.WARNING,
        category="Hydro production model",
        title=f"FP turbined-flow windows and point counts not converted ({len(flagged)})",
        summary=(
            "The listed FP records of dadger.rvN set a turbined-flow window or "
            "a number of discretization points. Only their volume window is "
            "converted: novomodelo fits each plant from zero to its maximum "
            "turbined flow with its own number of points, so the FPHA planes "
            "can differ from DECOMP's."
        ),
        table=DiagnosticTable(
            columns=["Code", "From stage"],
            rows=flagged,
            justify=["right", "right"],
            caption="Stage ids are 0-based.",
        ),
    )


class _MonthlyMeans(Protocol):
    @property
    def valores(self) -> pd.DataFrame | None: ...


def fpha_config(
    effective: EffectiveCadastro,
    mlt: _MonthlyMeans | None,
    code: int,
    stage_index: int,
    windows: VolumeWindowRule,
    *,
    turbined_fit_max_m3s: float,
    pinned_volume_hm3: float | None = None,
) -> dict:
    """Plant *code*'s computed ``fpha_config`` at *stage_index*: its volume
    ``fitting_window``, its ``turbined_fit_max_m3s``
    (:attr:`~novomodelo_bridge.decomp.converters.hydro.TurbineLimits.fit_maxima`)
    and, when :func:`spillage_fit_max` has one, its ``spillage_fit_max_m3s``.

    The window is *windows*' band, or the single volume *pinned_volume_hm3*
    (hm³) when given, which fits the planes at that volume's forebay level
    with a zero volume coefficient.
    """
    fitting_window = (
        windows.fitting_window(effective, code, stage_index)
        if pinned_volume_hm3 is None
        else {"volume_min_hm3": pinned_volume_hm3, "volume_max_hm3": pinned_volume_hm3}
    )
    config: dict = {
        "source": "computed",
        "fitting_window": fitting_window,
        "turbined_fit_max_m3s": turbined_fit_max_m3s,
    }
    spillage_max = spillage_fit_max(effective, mlt, code, stage_index)
    if spillage_max is not None:
        config["spillage_fit_max_m3s"] = spillage_max
    return config


def spillage_fit_max(
    effective: EffectiveCadastro,
    mlt: _MonthlyMeans | None,
    code: int,
    stage_index: int,
) -> float | None:
    """The FPHA spillage fit range (m³/s) of plant *code* at *stage_index*, from
    the ``mlt.dat`` means of the inflow gauge in force (``AC NUMPOS``, else the
    ``hidr.dat`` posto; see
    :func:`~novomodelo_bridge.core.productivity.fpha_spillage_fit_max_m3s`).

    ``None`` without ``mlt.dat``, for a gauge it does not list, or for a gauge
    without a positive mean.
    """
    table = mlt.valores if mlt is not None else None
    posto = effective.inflow_gauge(code, stage_index)
    if table is None or str(posto) not in table.columns:
        return None
    return fpha_spillage_fit_max_m3s(posto, table[str(posto)].tolist())


def spill_outside_tailrace(
    effective: EffectiveCadastro, stage_models: Mapping[int, Sequence[dict]]
) -> Diagnostic | None:
    """:func:`~novomodelo_bridge.core.tailrace.spill_outside_tailrace_diagnostic`
    for the FPHA stages of *stage_models* (per plant code, one model per
    stage) whose plant keeps its spilled flow out of the tailrace, or ``None``.
    """
    rows: list[list[object]] = []
    for code, models in sorted(stage_models.items()):
        stages = [
            index
            for index, model in enumerate(models)
            if model["model"] == "fpha"
            and effective.value(code, "influencia_vertimento_canal_fuga", index) == 0
        ]
        if stages:
            rows.append(
                [
                    code,
                    str(effective.base.loc[code, "nome_usina"]).strip(),
                    format_stage_ranges(stages),
                ]
            )
    return spill_outside_tailrace_diagnostic(rows) if rows else None


def mlt_absent_diagnostic(plant_count: int) -> Diagnostic:
    """WARNING for a deck with FPHA plants and no ``mlt.dat``."""
    return Diagnostic(
        code="fpha-mlt-absent",
        severity=Severity.WARNING,
        category="Hydro production model",
        title="FPHA spillage range without mlt.dat",
        summary=(
            "The deck has no mlt.dat, so the spillage coefficient of "
            f"{counted(plant_count, 'FPHA plant')} is fit over twice the plant's "
            "maximum turbined flow. "
            "DECOMP fits it over twice the largest monthly long-term mean inflow "
            "of the plant's gauge. A plant whose floods exceed the narrower range "
            "can have its spillage held down by its own production function."
        ),
        remediation="Add the deck's mlt.dat to the deck directory.",
    )


def _plant_vha_curve(
    effective: EffectiveCadastro,
    code: int,
    stage_volumes: StageVolumes,
    evaporation_volumes: Mapping[int, Mapping[int, float]],
) -> tuple[list[float], list[float], list[float]] | None:
    """Plant *code*'s sampled ``(volumes, heights, areas)`` VHA curve before
    :func:`convert_hydro_geometry` holds its areas (:func:`hold_area_dips`) and
    covers the declared storage range (:func:`cover_storage_range`), ``None``
    when its volume→cota polynomial is degenerate."""
    base = effective.base.loc[code]
    ca_coeffs = base_polynomial(effective.base, code, "cota_area")
    if code not in effective.stage_level_codes:
        vc_coeffs = effective.cota_polynomial(code, 0)
        if all(c == 0.0 for c in vc_coeffs):
            return None
        vmin, vmax = storage_envelope(effective, code)
        return sample_vha_curve(vc_coeffs, ca_coeffs, vmin, vmax, VHA_CURVE_POINTS)
    vc_base = base_polynomial(effective.base, code, "volume_cota")
    if all(c == 0.0 for c in vc_base):
        return None
    points = stage_volumes[code]
    # TRACKED NOVOMODELO-GAP (C58): novomodelo reads one evaporation reference
    # volume per month, so each month's volume gets a zero-slope area plateau;
    # the decomp-ac-cotvol-held-levels note says so.
    monthly = evaporation_volumes[code]
    # TRACKED NOVOMODELO-GAP (C57): novomodelo's hydro_geometry.parquet has no
    # stage axis, so a plant whose AC registers set its level gets one hidr.dat
    # curve with each stage's point, prolonged past the physical range where a
    # point lies outside it, and hydros.json declares the widened range so the
    # fitting window reaches the point; the decomp-ac-curve-extended note lists
    # these plants.
    return sample_vha_curve(
        vc_base,
        ca_coeffs,
        float(base["volume_minimo"]),
        float(base["volume_maximo"]),
        VHA_CURVE_POINTS,
        stage_points=[
            (s.volume_hm3, s.forebay_cota_m) for s in points if s is not None
        ],
        plateau_volumes=list(monthly.values()),
    )


def convert_hydro_geometry(
    effective: EffectiveCadastro,
    id_map: DecompIdMap,
    *,
    hydros: Sequence[Mapping[str, Any]] = (),
    stage_volumes: StageVolumes,
    evaporation_volumes: Mapping[int, Mapping[int, float]],
) -> pa.Table:
    """Build ``system/hydro_geometry.parquet`` (volume→height→area VHA curves).

    Mirrors :func:`novomodelo_bridge.newave.converters.hydro.generate_hydro_geometry`:
    each plant's curve is :func:`sample_vha_curve` over
    :data:`VHA_CURVE_POINTS` uniform volumes, with the base ``a*_cota_area``
    height→area polynomial. A plant outside ``stage_level_codes`` reads the
    effective stage-0 (post-``AC COTVOL``) volume→cota polynomial over its
    :func:`storage_envelope`.

    A plant of :attr:`EffectiveCadastro.stage_level_codes` reads the base
    volume→cota polynomial over the base ``(volume_minimo, volume_maximo)``
    range, never over the range ``hydros.json`` declares for it, which is a
    single volume for a reservoir held at one level. Each point of its
    *stage_volumes* entry is an exact row at the stage's volume and forebay
    cota, where novomodelo then reads that cota; past an end of the range the
    polynomial is sampled at the same step out to the farthest point on that
    side. Each of its *evaporation_volumes* starts an area plateau, where
    novomodelo's evaporation then reads a zero area slope; a stage point on the
    plateau keeps its row, at the plateau's area.

    *evaporation_volumes* must be the mapping
    :func:`~novomodelo_bridge.decomp.converters.hydro.convert_hydros` writes:
    the plateau holds only at the very float ``hydros.json`` holds, and
    novomodelo reads the area slope 1 ulp below a plateau off the real curve.

    Emitted for every converted plant with a non-degenerate cota polynomial (so
    any plant is a valid backwater reference for its upstream FPHA neighbour);
    a run-of-river plant (``vmin == vmax``) contributes a single point;
    heights/areas are clamped to ``>= 0``, and an area that falls as the volume
    rises is held flat (:func:`hold_area_dips`). The first and last rows cover the
    storage range the *hydros* entries of ``hydros.json`` declare: an end the
    curve stops short of gains a flat row (:func:`cover_storage_range`), and
    no row is removed, so every stage point stays a row.
    """
    hydro_ids: list[int] = []
    volumes: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    area_dips: list[tuple[int, str, AreaDip]] = []
    declared = declared_storage_ranges(hydros)

    for code in id_map.hydro_codes:
        if code not in effective.base.index:
            continue
        curve = _plant_vha_curve(effective, code, stage_volumes, evaporation_volumes)
        if curve is None:
            continue
        grid, plant_heights, plant_areas = curve
        plant_areas, dip = hold_area_dips(grid, plant_areas)
        if dip is not None:
            name = str(effective.base.loc[code, "nome_usina"]).strip()
            area_dips.append((code, name, dip))
        hydro_id = id_map.hydro_id(code)
        if hydro_id in declared:
            grid, plant_heights, plant_areas = cover_storage_range(
                grid, plant_heights, plant_areas, declared[hydro_id]
            )
        hydro_ids.extend([hydro_id] * len(grid))
        volumes.extend(grid)
        heights.extend(plant_heights)
        areas.extend(plant_areas)

    if area_dips:
        emit(area_dips_diagnostic(area_dips), logger=_LOG)

    return pa.table(
        {
            "hydro_id": pa.array(hydro_ids, type=pa.int32()),
            "volume_hm3": pa.array(volumes, type=pa.float64()),
            "height_m": pa.array(heights, type=pa.float64()),
            "area_km2": pa.array(areas, type=pa.float64()),
        },
        schema=_GEOMETRY_SCHEMA,
    )
