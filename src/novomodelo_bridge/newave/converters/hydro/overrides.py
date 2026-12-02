"""Source-file override readers for hydro entity conversion.

Reads MODIF.DAT (permanent + temporal overrides and diversion channels) and
GHMIN.DAT. The package's lowest layer: imports nothing from a sibling
submodule.

MODIF.DAT volume records (VOLMAX, VOLMIN, VMAXT, VMINT) carry a unit column:
``h`` is hm³ and ``%`` is a percentage of the plant's useful volume. The
percentage always resolves against the ``hidr.dat`` registry volumes, never
against a volume another record already changed, so the result does not
depend on record order.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeGuard

import pandas as pd
from inewave.newave.modelos.modif import (
    CDESVIO,
    CFUGA,
    CMONT,
    COTAREA,
    NUMCNJ,
    NUMMAQ,
    POTEFE,
    TURBMAXT,
    TURBMINT,
    USINA,
    VAZMIN,
    VAZMINT,
    VMAXT,
    VMINT,
    VOLCOTA,
    VOLMAX,
    VOLMIN,
)

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.pandas_utils import as_float, as_int
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.horizon import (
    POST_STUDY_YEAR,
    StudyHorizon,
    seasonal_step_function,
)

if TYPE_CHECKING:
    from cfinterface.components.register import Register
    from inewave.newave import Modif

_LOG = logging.getLogger(__name__)


# Temporal (dated) MODIF.DAT record types and the attribute holding each value.
_TEMPORAL_VALUE_ATTR = {
    "VAZMINT": "vazao",
    "VMAXT": "volume",
    "VMINT": "volume",
    "CFUGA": "nivel",
    "CMONT": "nivel",
    "TURBMINT": "turbinamento",
    "TURBMAXT": "turbinamento",
}
_TEMPORAL_OVERRIDE_TYPES = frozenset(_TEMPORAL_VALUE_ATTR)
# Every temporal record but VAZMINT carries a required start date and no PRE/POS marker.
_DATED_OVERRIDE_TYPES = _TEMPORAL_OVERRIDE_TYPES - {"VAZMINT"}

type _DatedRecord = VMAXT | VMINT | CFUGA | CMONT | TURBMINT | TURBMAXT


def _is_record[R: Register](rec: Register, kind: type[R]) -> TypeGuard[R]:
    """Whether *rec* is a ``kind`` register, matched by class name as the module
    dispatches records."""
    return type(rec).__name__ == kind.__name__


def _is_dated(rec: Register) -> TypeGuard[_DatedRecord]:
    return type(rec).__name__ in _DATED_OVERRIDE_TYPES


def _raw_unit(rec: object) -> str:
    raw = getattr(rec, "unidade", None)
    return raw if isinstance(raw, str) else ""


def _volume_unit(rec: object) -> str | None:
    """``"h"`` (hm³) or ``"%"`` (percent of the useful volume) of a MODIF.DAT
    volume record; ``None`` when its ``unidade`` column is absent or unknown."""
    unit = _raw_unit(rec).strip().lower()
    if unit in ("h", "hm3", "hm³"):
        return "h"
    if unit == "%":
        return "%"
    return None


def _polynomial_coefficients(raw: Sequence[float | None]) -> list[float]:
    """The coefficients of a MODIF.DAT polynomial record, a0 first.

    A blank field is a zero coefficient, not a missing one: a low-order
    polynomial leaves its tail blank instead of spelling out ``0.``.
    """
    return [0.0 if value is None or pd.isna(value) else float(value) for value in raw]


def percent_of_useful_volume(percent: float, vol_min: float, vol_max: float) -> float:
    """hm³ for a MODIF.DAT volume given as a percentage of the useful volume."""
    return vol_min + (percent / 100.0) * (vol_max - vol_min)


def _emit_unknown_volume_units(
    code: str, scope: str, records: list[tuple[int, str, str, str]], assumed: str
) -> None:
    if not records:
        return
    emit(
        Diagnostic(
            code=code,
            severity=Severity.WARNING,
            category="Cadastro overrides",
            title=f"Volume records with an unknown unit ({len(records)})",
            summary=(
                f"The listed {scope} volume records in modif.dat give a "
                "unit other than 'h' (hm³) or '%' (percent of the useful "
                f"volume), so the conversion reads their values as {assumed}."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Record", "Unit"],
                rows=[list(record) for record in records],
                justify=["right", "left", "left", "left"],
            ),
            remediation="Write 'h' or '%' in the unit field of the listed records.",
        ),
        logger=_LOG,
    )


def _plant_blocks(modif: Modif) -> list[tuple[int, str, list[Register]]]:
    """Each plant's code, ``USINA`` name and ``modif.dat`` records, in the order
    the plants first appear.

    Only a plant's first ``USINA`` block counts, as in ``Modif.modificacoes_usina``;
    ``modif-records-ignored`` reports the records left out.
    """
    usinas = modif.usina(df=True)
    if usinas is None or usinas.empty:
        return []
    if usinas["codigo"].isna().any():
        raise FieldParseError(
            "modif.dat: a USINA record has no plant code",
            path="modif.dat",
            field="USINA",
        )
    names: dict[int, str] = {}
    for code, name in zip(usinas["codigo"], usinas["nome"], strict=True):
        names.setdefault(as_int(code), str(name).strip())
    _emit_ignored_records(modif, names)
    return [
        (code, name, modif.modificacoes_usina(code) or [])
        for code, name in names.items()
    ]


def _emit_ignored_records(modif: Modif, names: dict[int, str]) -> None:
    """Warn about the records outside every plant's first ``USINA`` block.

    The NEWAVE manual allows one block per plant, so a repeated plant's later
    blocks are ignored, and a record before the first ``USINA`` record belongs
    to no plant. Header and comment lines read as ``DefaultRegister``, not as
    records.
    """
    ignored: dict[int | None, Counter[str]] = {}
    plant: int | None = None
    in_first_block = False
    seen: set[int | None] = set()
    for register in modif.data:
        if _is_record(register, USINA):
            plant = register.codigo
            in_first_block = plant not in seen
            seen.add(plant)
        elif not in_first_block and type(register).__name__ != "DefaultRegister":
            ignored.setdefault(plant, Counter())[type(register).__name__] += 1
    if not ignored:
        return
    total = sum(counts.total() for counts in ignored.values())
    emit(
        Diagnostic(
            code="modif-records-ignored",
            severity=Severity.WARNING,
            category="Cadastro overrides",
            title=f"modif.dat records ignored ({total})",
            summary=(
                "The listed modif.dat records lie outside a plant's first USINA "
                "block, so the conversion leaves them out: the NEWAVE manual "
                "allows one block per plant, and a record before the first USINA "
                "record belongs to no plant."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "Records ignored"],
                rows=[
                    [
                        "" if code is None else code,
                        "before the first USINA" if code is None else names[code],
                        ", ".join(f"{count} {kind}" for kind, count in counts.items()),
                    ]
                    for code, counts in ignored.items()
                ],
                justify=["right", "left", "left"],
            ),
            remediation=(
                "Move the listed records into the plant's first USINA block in "
                "modif.dat."
            ),
        ),
        logger=_LOG,
    )


def _apply_permanent_overrides(
    cadastro: pd.DataFrame, case: NewaveCase
) -> pd.DataFrame:
    """Apply MODIF.DAT permanent overrides to the hidr.dat cadastro.

    Reads ``MODIF.DAT`` from *case* and applies its permanent (undated)
    override records to a *copy* of *cadastro*.  The original DataFrame is
    not mutated.

    Parameters
    ----------
    cadastro:
        The ``Hidr.cadastro`` DataFrame indexed by ``codigo_usina``.
    case:
        Parsed the source model case.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with permanent overrides applied.
    """
    modif = case.modif
    if modif is None:
        _LOG.debug("MODIF.DAT not found; skipping permanent overrides.")
        return cadastro

    result = cadastro.copy()

    # Ensure float dtype for columns that permanent overrides may assign floats
    # into.  Without this, pandas 2.x raises TypeError when the column was
    # inferred as int64 (e.g. vazao_minima_historica=[0, 0]).
    _float_override_cols = (
        "vazao_minima_historica",
        "volume_maximo",
        "volume_minimo",
    )
    for _col in _float_override_cols:
        if _col in result.columns and result[_col].dtype.kind == "i":
            result[_col] = result[_col].astype(float)

    # Loop-accumulate-then-emit-once: one record per skipped plant/record,
    # emitted after the loop (see the module's finalize_diagnostics de-dup).
    uncadastred: list[tuple[int, str]] = []
    unsupported_perm: list[tuple[int, str, str]] = []
    unit_unknown: list[tuple[int, str, str, str]] = []

    for code, name, records in _plant_blocks(modif):
        if code not in result.index:
            uncadastred.append((code, name))
            continue

        for rec in records:
            type_name = type(rec).__name__

            # Temporal records and CDESVIO are converted elsewhere, not into the cadastro.
            if type_name in _TEMPORAL_OVERRIDE_TYPES or _is_record(rec, CDESVIO):
                continue

            if _is_record(rec, VAZMIN):
                result.loc[code, "vazao_minima_historica"] = as_float(rec.vazao)

            elif _is_record(rec, VOLMAX) or _is_record(rec, VOLMIN):
                unit = _volume_unit(rec)
                if unit is None:
                    unit_unknown.append((code, name, type_name, _raw_unit(rec)))
                    unit = "h"
                value = as_float(rec.volume)
                if unit == "%":
                    base = cadastro.loc[code]
                    value = percent_of_useful_volume(
                        value,
                        float(base["volume_minimo"]),
                        float(base["volume_maximo"]),
                    )
                column = "volume_maximo" if type_name == "VOLMAX" else "volume_minimo"
                result.loc[code, column] = value

            elif _is_record(rec, NUMCNJ):
                result.loc[code, "numero_conjuntos_maquinas"] = int(rec.numero)

            elif _is_record(rec, NUMMAQ):
                set_num = as_int(rec.conjunto)
                n_maq = as_int(rec.numero_maquinas)
                result.loc[code, f"maquinas_conjunto_{set_num}"] = n_maq

            elif _is_record(rec, POTEFE):
                # ``potencia_nominal_conjunto_*`` is the conjunto's POTEF.
                set_num = as_int(rec.conjunto)
                result.loc[code, f"potencia_nominal_conjunto_{set_num}"] = as_float(
                    rec.potencia
                )

            elif _is_record(rec, VOLCOTA):
                result.loc[code, [f"a{i}_volume_cota" for i in range(5)]] = (
                    _polynomial_coefficients(rec.polinomio_volume_cota)
                )

            elif _is_record(rec, COTAREA):
                result.loc[code, [f"a{i}_cota_area" for i in range(5)]] = (
                    _polynomial_coefficients(rec.polinomio_cota_area)
                )

            elif type_name == "DefaultRegister":
                # inewave emits DefaultRegister for records it does not model.
                # These are benign for the conversion, so log at debug level
                # only — no user-facing warning.
                _LOG.debug(
                    "MODIF.DAT contains an unmodeled record (DefaultRegister)"
                    " for plant %d; skipping.",
                    code,
                )

            else:
                unsupported_perm.append((code, name, type_name))

    if uncadastred:
        emit(
            Diagnostic(
                code="modif-override-plant-uncadastred",
                severity=Severity.INFO,
                category="Cadastro overrides",
                title=f"modif.dat plants not in hidr.dat ({len(uncadastred)})",
                summary=(
                    "The listed plants of modif.dat are not in "
                    "hidr.dat, so no plant of the case can take their records "
                    "and the conversion leaves them out."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name"],
                    rows=[[code, name] for code, name in uncadastred],
                    justify=["right", "left"],
                ),
            ),
            logger=_LOG,
        )
    if unsupported_perm:
        emit(
            Diagnostic(
                code="modif-permanent-override-unsupported",
                severity=Severity.WARNING,
                category="Cadastro overrides",
                title=f"modif.dat records not converted ({len(unsupported_perm)})",
                summary=(
                    "The listed modif.dat records are of a kind "
                    "the conversion does not read, so the case keeps the values "
                    "they would change in NEWAVE."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Record"],
                    rows=[list(record) for record in unsupported_perm],
                    justify=["right", "left", "left"],
                ),
            ),
            logger=_LOG,
        )
    _emit_unknown_volume_units(
        "modif-permanent-volume-unit-unknown", "permanent", unit_unknown, "hm³"
    )

    return result


@dataclass(frozen=True)
class DiversionRecord:
    """A ``CDESVIO`` record: the plant its channel diverts to, and the
    channel's maximum flow in m³/s (``None`` when the record gives none)."""

    target: int
    max_flow_m3s: float | None


def read_diversion_records(case: NewaveCase) -> dict[int, DiversionRecord]:
    """``{plant code: its CDESVIO record}`` from ``modif.dat``.

    A plant whose block has more than one keeps the last, as with the other
    permanent records. A flow inewave cannot parse reads as no flow given.

    Raises:
        FieldParseError: a record without an integer target code, diverting to
            its own plant, or with a negative or infinite flow.
    """
    modif = case.modif
    if modif is None:
        return {}
    records: dict[int, DiversionRecord] = {}
    for plant, _, registers in _plant_blocks(modif):
        for register in registers:
            if _is_record(register, CDESVIO):
                records[plant] = _diversion_record(plant, register)
    return records


def _diversion_record(plant: int, register: CDESVIO) -> DiversionRecord:
    target = register.codigo_usina_jusante
    if target is None:
        raise _cdesvio_error(
            f"the CDESVIO record of plant {plant} has no integer target plant code"
        )
    if target == plant:
        raise _cdesvio_error(f"the CDESVIO record of plant {plant} diverts to itself")
    max_flow = register.limite_vazao
    if max_flow is not None and (not math.isfinite(max_flow) or max_flow < 0.0):
        raise _cdesvio_error(
            f"the CDESVIO record of plant {plant} gives the maximum flow "
            f"{max_flow:g}; expected a non-negative number in m³/s"
        )
    return DiversionRecord(target, max_flow)


def _cdesvio_error(reason: str) -> FieldParseError:
    return FieldParseError(f"modif.dat: {reason}", path="modif.dat", field="CDESVIO")


def read_cadastro(case: NewaveCase) -> pd.DataFrame:
    """Read ``hidr.dat`` and apply permanent MODIF.DAT overrides.

    Parameters
    ----------
    case:
        Parsed the source model case.

    Returns
    -------
    pd.DataFrame
        The ``Hidr.cadastro`` DataFrame indexed by ``codigo_usina`` with all
        permanent MODIF.DAT overrides already applied.
    """
    cadastro = case.hidr.cadastro
    return _apply_permanent_overrides(cadastro, case)


def _extract_temporal_overrides(
    case: NewaveCase, confhd_codes: list[int]
) -> dict[int, list[dict]]:
    """Extract MODIF.DAT temporal overrides for plants in *confhd_codes*.

    Reads ``MODIF.DAT`` and returns a dict keyed by plant code.  Each value
    is a list of override dicts in file order::

        {"type": str, "month": int, "year": int | None,
         "period": "PRE" | "POS" | None, "value": float}

    A VAZMINT record may mark its year field ``PRE`` (pre-study period) or
    ``POS`` (post-study period); it then carries ``year=None`` and that
    ``period``. A VAZMINT record with no month, or with neither a year nor a
    marker, is skipped and reported.

    For CFUGA/CMONT the ``"value"`` field is the level in metres.  For
    TURBMINT/TURBMAXT it is the turbined flow in m³/s and for VAZMINT the flow
    in m³/s.  For VMAXT/VMINT it is the volume as stored in the record, with a
    ``"unit"`` key saying how to read it: ``"h"`` (hm³) or ``"%"`` (percent of
    the useful volume); a record with no recognisable unit is taken as ``"%"``
    and reported.

    Parameters
    ----------
    case:
        Parsed the source model case.
    confhd_codes:
        List of plant codes present in the study (from confhd.dat).  Records
        for plants not in this list are excluded.

    Returns
    -------
    dict[int, list[dict]]
        Temporal override records per plant code.  Empty dict if MODIF.DAT is
        absent.
    """
    modif = case.modif
    if modif is None:
        _LOG.debug("MODIF.DAT not found; no temporal overrides extracted.")
        return {}

    confhd_set = set(confhd_codes)
    result: dict[int, list[dict]] = {}

    # Loop-accumulate-then-emit-once (see _apply_permanent_overrides above).
    undated: list[tuple[int, str, str]] = []
    unit_unknown: list[tuple[int, str, str, str]] = []

    for code, name, records in _plant_blocks(modif):
        if code not in confhd_set:
            continue

        plant_overrides: list[dict] = []
        for rec in records:
            type_name = type(rec).__name__
            unit: str | None = None

            # Only VAZMINT admits the PRE/POS markers, so only it reads them.
            if _is_record(rec, VAZMINT):
                period = rec.periodo
                start = rec.data_inicio
                if rec.mes is None or (period is None and start is None):
                    undated.append((code, name, type_name))
                    continue
                month = int(rec.mes)
                year = None if period is not None or start is None else int(start.year)
            elif _is_dated(rec):
                period = None
                month = int(rec.data_inicio.month)
                year = int(rec.data_inicio.year)
                # VMAXT/VMINT carry a unit column ('h' hm³ or '%' of useful volume);
                # a record with no recognisable unit is taken as '%' and reported.
                if type_name in ("VMAXT", "VMINT"):
                    unit = _volume_unit(rec)
                    if unit is None:
                        unit_unknown.append((code, name, type_name, _raw_unit(rec)))
                        unit = "%"
            else:
                continue

            override: dict = {
                "type": type_name,
                "month": month,
                "year": year,
                "period": period,
                "value": float(getattr(rec, _TEMPORAL_VALUE_ATTR[type_name])),
            }
            if unit is not None:
                override["unit"] = unit
            plant_overrides.append(override)

        if plant_overrides:
            result.setdefault(code, []).extend(plant_overrides)

    if undated:
        emit(
            Diagnostic(
                code="modif-temporal-override-undated",
                severity=Severity.WARNING,
                category="Cadastro overrides",
                title=f"Dated modif.dat records without a date ({len(undated)})",
                summary=(
                    "The listed dated modif.dat records have no month, or "
                    "neither a year nor a PRE/POS marker, so the conversion "
                    "leaves them out and the case keeps the values they would "
                    "change."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Record"],
                    rows=[list(record) for record in undated],
                    justify=["right", "left", "left"],
                ),
                remediation=(
                    "Give each listed record a month and either a year or a "
                    "PRE/POS marker in modif.dat."
                ),
            ),
            logger=_LOG,
        )
    _emit_unknown_volume_units(
        "modif-temporal-volume-unit-unknown",
        "dated",
        unit_unknown,
        "a percentage of the useful volume",
    )

    return result


def _read_ghmin_per_stage(
    case: NewaveCase, horizon: StudyHorizon
) -> dict[int, dict[int, float]]:
    """Read GHMIN.DAT and expand into ``{plant_code: {stage_0based: min_gen_mw}}``.

    GHMIN values are time-varying minimum-generation requirements in MWmes that
    source-model enforces per plant per stage.  Each (plant, month, year) record sets
    the value from that stage forward until the next record overrides it (step
    function).  Records with ``year == 9999`` are post-study seasonal entries: each
    calendar month they appear for becomes the value used in every post-study stage with
    that calendar month, falling back to a seasonal repeat of the last 12 study stages
    for unspecified months. A shortened horizon ignores them: they describe the deck's
    own post-study, so every post-study stage takes the seasonal repeat.

    Only ``patamar == 0`` rows are used — they represent the all-blocks
    mean, which matches the per-stage granularity of
    ``hydro_bounds.parquet``.

    Returns an empty mapping when ``GHMIN.DAT`` is absent.

    Parameters
    ----------
    case:
        Parsed the source model case.
    horizon:
        Novomodelo stage 0 corresponds to its start calendar month; stages from
        ``study_months`` on are post-study.
    """
    ghmin = case.ghmin
    if ghmin is None:
        _LOG.debug("GHMIN.DAT not found; emitting no per-stage min_generation.")
        return {}

    df = ghmin.geracoes
    if df is None or df.empty:
        return {}

    patamar0 = df[df["patamar"] == 0]
    if patamar0.empty:
        return {}

    result: dict[int, dict[int, float]] = {}
    for code, group in patamar0.groupby("codigo_usina"):
        code_int = int(code)
        study_changes: list[tuple[int, float]] = []
        pos_by_month: dict[int, float] = {}
        for _, row in group.iterrows():
            dt = row["data"]
            yr = int(dt.year)
            mo = int(dt.month)
            value = float(row["geracao"])
            if yr == POST_STUDY_YEAR:
                if not horizon.is_shortened:
                    pos_by_month[mo] = value
                continue
            sid = horizon.stage_of(yr, mo)
            if sid < 0:
                sid = 0
            study_changes.append((sid, value))
        study_changes.sort()

        per_stage: dict[int, float] = {}
        # Step function across the study period.
        if study_changes:
            first_stage = study_changes[0][0]
            cp_idx = 0
            current: float | None = None
            for stage_id in range(first_stage, horizon.study_months):
                while (
                    cp_idx < len(study_changes) and study_changes[cp_idx][0] <= stage_id
                ):
                    current = study_changes[cp_idx][1]
                    cp_idx += 1
                if current is not None:
                    per_stage[stage_id] = current

        # Seasonal pattern for post-study: prefer explicit POS entries
        # for each calendar month; fall back to the last study year's
        # value for that calendar month.
        if horizon.total_stages > horizon.study_months:
            last_year_seasonal: dict[int, float] = {}
            for stage_id in range(horizon.study_months, horizon.study_months + 12):
                source = horizon.post_study_source_stage(stage_id, seasonalize=True)
                if source is not None and source in per_stage:
                    cal = horizon.year_month(stage_id)[1]
                    last_year_seasonal[cal] = per_stage[source]

            for stage_id in range(horizon.study_months, horizon.total_stages):
                cal = horizon.year_month(stage_id)[1]
                if cal in pos_by_month:
                    per_stage[stage_id] = pos_by_month[cal]
                elif cal in last_year_seasonal:
                    per_stage[stage_id] = last_year_seasonal[cal]

        if per_stage:
            result[code_int] = per_stage

    return result


def _per_stage_drop_overrides(
    drop_overrides: list[dict],
    case: NewaveCase,
    total_stages: int,
) -> list[tuple[float | None, float | None]]:
    """Per-stage effective ``(CFUGA, CMONT)`` from MODIF.DAT dated records.

    Each record holds from its stage until the next record of the same type,
    and records before the horizon fold in at stage 0. The post-study tail
    follows ``sazonaliza_cfuga_cmont`` (the source model's seasonal flag for
    the static periods) through :func:`seasonal_step_function`: ``1`` repeats
    the last study year's levels month by month, ``0`` holds the last study
    stage's level. Never a per-month pattern built from the latest record
    naming each month: an earlier year's month would then reappear in the
    last study year and in every post-study year.

    Shared by :func:`_per_stage_productivities` (point ρ, combined with
    VOLREF_SAZ), and by :func:`_per_stage_equivalent_productivities` (PRODT) and
    the per-stage capacity caps, which both ignore VOLREF_SAZ.
    """
    if not drop_overrides:
        return [(None, None)] * total_stages

    horizon = replace(case.horizon, total_stages=total_stages)
    seasonalize = int(getattr(case.dger, "sazonaliza_cfuga_cmont", 0) or 0) == 1

    def levels(kind: str) -> list[float | None]:
        by_stage = seasonal_step_function(
            [
                (int(o["year"]), int(o["month"]), float(o["value"]))
                for o in drop_overrides
                if o["type"] == kind
            ],
            float,
            seasonalize=seasonalize,
            horizon=horizon,
        )
        return [by_stage.get(stage_id) for stage_id in range(total_stages)]

    return list(zip(levels("CFUGA"), levels("CMONT"), strict=True))
