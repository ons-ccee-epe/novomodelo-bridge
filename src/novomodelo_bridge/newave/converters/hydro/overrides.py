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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    VAZMAXT,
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
from novomodelo_bridge.newave.switches import PostStudyFlags

if TYPE_CHECKING:
    from cfinterface.components.register import Register
    from inewave.newave import Modif

_LOG = logging.getLogger(__name__)


# Temporal (dated) MODIF.DAT record types and the attribute holding each value.
_TEMPORAL_VALUE_ATTR = {
    "VAZMINT": "vazao",
    "VAZMAXT": "vazao",
    "VMAXT": "volume",
    "VMINT": "volume",
    "CFUGA": "nivel",
    "CMONT": "nivel",
    "TURBMINT": "turbinamento",
    "TURBMAXT": "turbinamento",
}
TEMPORAL_OVERRIDE_TYPES = frozenset(_TEMPORAL_VALUE_ATTR)
# Every temporal record but VAZMINT carries a required start date and no PRE/POS marker.
_DATED_OVERRIDE_TYPES = TEMPORAL_OVERRIDE_TYPES - {"VAZMINT"}

type _DatedRecord = VMAXT | VMINT | CFUGA | CMONT | TURBMINT | TURBMAXT | VAZMAXT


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
    code: str, scope: str, records: Sequence[tuple[int, str, str, str]], assumed: str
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


type _Block = tuple[int, str, list[Register]]


@dataclass(frozen=True)
class ModifPlantBlocks:
    """The plant blocks of ``modif.dat``, split by each plant's MODIF flag in
    ``confhd.dat``; the findings are values, emitted by the converters.

    ``kept`` holds the ``(code, USINA name, records)`` of the blocks the
    conversion applies: a plant with MODIF 1, or one ``confhd.dat`` does not
    declare. ``skipped_rows`` is ``[code, name, records skipped]`` for each MODIF 0
    plant whose block holds records, ``flag_without_block_rows`` is
    ``[code, confhd name]`` for each MODIF 1 plant with no block, and ``ignored``
    is the ``modif-records-ignored`` diagnostic over the MODIF 1 and undeclared
    plants, or ``None``.
    """

    kept: list[_Block]
    skipped_rows: list[list[object]]
    flag_without_block_rows: list[list[object]]
    ignored: Diagnostic | None


def modif_plant_blocks(case: NewaveCase) -> ModifPlantBlocks:
    """Split ``modif.dat``'s plant blocks by the MODIF flag of ``confhd.dat``.

    NEWAVE applies a plant's block only when its MODIF flag is 1 and keeps the
    ``hidr.dat`` data otherwise, so a MODIF 0 plant's whole block stays out of
    ``kept``. Pure: it emits nothing, so a reader outside the conversion can use
    it; the converters emit the findings.

    Raises:
        FieldParseError: a ``USINA`` record has no plant code.
        ValueError: ``confhd.dat`` has no plant table.
    """
    plants = case.hydro_plants
    modif = case.modif
    blocks = [] if modif is None else _read_blocks(modif)
    with_block = {code for code, _, _ in blocks}
    modified: dict[int, bool] = {}
    flag_without_block_rows: list[list[object]] = []
    for code, name, flag in zip(
        plants["codigo_usina"],
        plants["nome_usina"],
        plants["usina_modificada"],
        strict=True,
    ):
        plant = as_int(code)
        modified[plant] = as_int(flag) != 0
        if modified[plant] and plant not in with_block:
            flag_without_block_rows.append([plant, str(name).strip()])
    kept: list[_Block] = []
    skipped_rows: list[list[object]] = []
    for block in blocks:
        code, name, records = block
        if modified.get(code, True):
            kept.append(block)
        elif kinds := _record_kinds(records):
            skipped_rows.append([code, name, _format_kinds(kinds)])
    ignored = (
        None
        if modif is None
        else _ignored_records(
            modif,
            {code: name for code, name, _ in blocks},
            {code for code, flagged in modified.items() if not flagged},
        )
    )
    return ModifPlantBlocks(kept, skipped_rows, flag_without_block_rows, ignored)


def _emit_modif_findings(found: ModifPlantBlocks) -> None:
    """Emit what :func:`modif_plant_blocks` found. Every converter that reads the
    blocks emits it, with the same summaries and rows, so the sink keeps one copy
    of each finding."""
    if found.ignored is not None:
        emit(found.ignored, logger=_LOG)
    if found.skipped_rows:
        emit(
            Diagnostic(
                code="modif-block-skipped-unmodified-plant",
                severity=Severity.WARNING,
                category="Cadastro overrides",
                title=(
                    "modif.dat blocks skipped: MODIF 0 in confhd.dat "
                    f"({len(found.skipped_rows)})"
                ),
                summary=(
                    "The listed plants have a modif.dat block but MODIF 0 in "
                    "confhd.dat. The NEWAVE manual defines MODIF 0 as keeping the "
                    "plant's hidr.dat data, so the conversion leaves the whole "
                    "block out and each plant keeps its hidr.dat data."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Records skipped"],
                    rows=found.skipped_rows,
                    justify=["right", "left", "left"],
                ),
                remediation=(
                    "Set MODIF to 1 in confhd.dat for each plant whose modif.dat "
                    "block should apply."
                ),
            ),
            logger=_LOG,
        )
    if found.flag_without_block_rows:
        emit(
            Diagnostic(
                code="modif-flag-without-block",
                severity=Severity.INFO,
                category="Cadastro overrides",
                title=(
                    "MODIF 1 in confhd.dat without a modif.dat block "
                    f"({len(found.flag_without_block_rows)})"
                ),
                summary=(
                    "The listed plants have MODIF 1 in confhd.dat but no block in "
                    "modif.dat, or the deck has no modif.dat, so the conversion "
                    "applies nothing to them and they keep their hidr.dat data, as "
                    "NEWAVE does."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name"],
                    rows=found.flag_without_block_rows,
                    justify=["right", "left"],
                ),
            ),
            logger=_LOG,
        )


def _read_blocks(modif: Modif) -> list[_Block]:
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
    return [
        (code, name, modif.modificacoes_usina(code) or [])
        for code, name in names.items()
    ]


def _record_kinds(records: Sequence[Register]) -> Counter[str]:
    """The count of each record kind in *records*; header and comment lines read as
    ``DefaultRegister``, not as records."""
    return Counter(
        kind for rec in records if (kind := type(rec).__name__) != "DefaultRegister"
    )


def _format_kinds(kinds: Counter[str]) -> str:
    return ", ".join(f"{count} {kind}" for kind, count in kinds.items())


def _ignored_records(
    modif: Modif, names: dict[int, str], unmodified: set[int]
) -> Diagnostic | None:
    """The ``modif-records-ignored`` diagnostic for the records outside every plant's
    first ``USINA`` block, or ``None``; the plants in *unmodified* are left out,
    as the conversion reads none of their blocks.

    The NEWAVE manual allows one block per plant, so a repeated plant's later
    blocks are ignored, and a record before the first ``USINA`` record belongs
    to no plant.
    """
    if not names:
        return None
    ignored: dict[int | None, Counter[str]] = {}
    plant: int | None = None
    in_first_block = False
    seen: set[int | None] = set()
    for register in modif.data:
        if _is_record(register, USINA):
            plant = register.codigo
            in_first_block = plant not in seen
            seen.add(plant)
        elif (
            not in_first_block
            and plant not in unmodified
            and type(register).__name__ != "DefaultRegister"
        ):
            ignored.setdefault(plant, Counter())[type(register).__name__] += 1
    if not ignored:
        return None
    total = sum(counts.total() for counts in ignored.values())
    return Diagnostic(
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
                    _format_kinds(counts),
                ]
                for code, counts in ignored.items()
            ],
            justify=["right", "left", "left"],
        ),
        remediation=(
            "Move the listed records into the plant's first USINA block in modif.dat."
        ),
    )


@dataclass(frozen=True)
class PermanentOverrides:
    """What :func:`permanent_overrides` read from the permanent ``modif.dat``
    records; the findings are values, emitted by the converters.

    ``cadastro`` is the overridden copy and ``vazmin_floors`` maps each plant whose
    ``VAZMIN`` record set its minimum outflow to that value in m³/s. The rest are
    the rows of ``modif-override-plant-uncadastred``,
    ``modif-permanent-override-unsupported`` and
    ``modif-permanent-volume-unit-unknown``: ``(code, name)``,
    ``(code, name, record)`` and ``(code, name, record, unit)``.
    """

    cadastro: pd.DataFrame
    vazmin_floors: Mapping[int, float]
    uncadastred: tuple[tuple[int, str], ...]
    unsupported: tuple[tuple[int, str, str], ...]
    unit_unknown: tuple[tuple[int, str, str, str], ...]


def permanent_overrides(
    cadastro: pd.DataFrame, blocks: ModifPlantBlocks
) -> PermanentOverrides:
    """Apply the permanent (undated) records of the *blocks* to a *copy* of *cadastro*.

    *cadastro* is the ``Hidr.cadastro`` DataFrame indexed by ``codigo_usina``;
    it is not mutated. Pure: it emits nothing, so a reader outside the conversion
    can use it; the converters emit the findings.
    """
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

    vazmin_floors: dict[int, float] = {}
    uncadastred: list[tuple[int, str]] = []
    unsupported_perm: list[tuple[int, str, str]] = []
    unit_unknown: list[tuple[int, str, str, str]] = []

    for code, name, records in blocks.kept:
        if code not in result.index:
            uncadastred.append((code, name))
            continue

        for rec in records:
            type_name = type(rec).__name__

            # Temporal records and CDESVIO are converted elsewhere, not into the cadastro.
            if type_name in TEMPORAL_OVERRIDE_TYPES or _is_record(rec, CDESVIO):
                continue

            if _is_record(rec, VAZMIN):
                vazmin_floors[code] = as_float(rec.vazao)
                result.loc[code, "vazao_minima_historica"] = vazmin_floors[code]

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

    return PermanentOverrides(
        result,
        vazmin_floors,
        tuple(uncadastred),
        tuple(unsupported_perm),
        tuple(unit_unknown),
    )


def _apply_permanent_overrides(
    cadastro: pd.DataFrame, case: NewaveCase
) -> pd.DataFrame:
    """:func:`permanent_overrides` over the blocks of *case*, emitting the gate's
    findings and the records'; *cadastro* itself when the case has no ``modif.dat``."""
    found = modif_plant_blocks(case)
    _emit_modif_findings(found)
    if case.modif is None:
        _LOG.debug("MODIF.DAT not found; skipping permanent overrides.")
        return cadastro

    applied = permanent_overrides(cadastro, found)
    if applied.uncadastred:
        emit(
            Diagnostic(
                code="modif-override-plant-uncadastred",
                severity=Severity.INFO,
                category="Cadastro overrides",
                title=f"modif.dat plants not in hidr.dat ({len(applied.uncadastred)})",
                summary=(
                    "The listed plants of modif.dat are not in "
                    "hidr.dat, so no plant of the case can take their records "
                    "and the conversion leaves them out."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name"],
                    rows=[[code, name] for code, name in applied.uncadastred],
                    justify=["right", "left"],
                ),
            ),
            logger=_LOG,
        )
    if applied.unsupported:
        emit(
            Diagnostic(
                code="modif-permanent-override-unsupported",
                severity=Severity.WARNING,
                category="Cadastro overrides",
                title=f"modif.dat records not converted ({len(applied.unsupported)})",
                summary=(
                    "The listed modif.dat records are of a kind "
                    "the conversion does not read, so the case keeps the values "
                    "they would change in NEWAVE."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Record"],
                    rows=[list(record) for record in applied.unsupported],
                    justify=["right", "left", "left"],
                ),
            ),
            logger=_LOG,
        )
    _emit_unknown_volume_units(
        "modif-permanent-volume-unit-unknown",
        "permanent",
        applied.unit_unknown,
        "hm³",
    )

    return applied.cadastro


@dataclass(frozen=True)
class DiversionRecord:
    """A ``CDESVIO`` record: the plant its channel diverts to, and the
    channel's maximum flow in m³/s (``None`` when the record gives none)."""

    target: int
    max_flow_m3s: float | None


def diversion_records(blocks: ModifPlantBlocks) -> dict[int, DiversionRecord]:
    """``{plant code: its CDESVIO record}`` from the ``modif.dat`` *blocks*
    :func:`modif_plant_blocks` keeps.

    A plant whose block has more than one keeps the last, as with the other
    permanent records. A flow inewave cannot parse reads as no flow given. Pure:
    it emits nothing, so a reader outside the conversion can use it.

    Raises:
        FieldParseError: a record without an integer target code, diverting to
            its own plant, or with a negative or infinite flow.
    """
    records: dict[int, DiversionRecord] = {}
    for plant, _, registers in blocks.kept:
        for register in registers:
            if _is_record(register, CDESVIO):
                records[plant] = _diversion_record(plant, register)
    return records


def read_diversion_records(case: NewaveCase) -> dict[int, DiversionRecord]:
    """:func:`diversion_records` over the blocks of *case*, emitting the gate's
    findings."""
    found = modif_plant_blocks(case)
    _emit_modif_findings(found)
    return diversion_records(found)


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


@dataclass(frozen=True)
class TemporalOverrides:
    """What :func:`temporal_overrides` read from the dated ``modif.dat`` records;
    the findings are values, emitted by the converters.

    ``records`` maps each plant code to its override dicts in file order. The rest
    are the rows of ``modif-temporal-override-undated`` and
    ``modif-temporal-volume-unit-unknown``: ``(code, name, record)`` and
    ``(code, name, record, unit)``.
    """

    records: dict[int, list[dict]]
    undated: tuple[tuple[int, str, str], ...]
    unit_unknown: tuple[tuple[int, str, str, str], ...]


def temporal_overrides(
    blocks: ModifPlantBlocks, confhd_codes: list[int]
) -> TemporalOverrides:
    """Extract the dated overrides of the plants in *confhd_codes* from the *blocks*.

    Pure: it emits nothing, so a reader outside the conversion can use it; the
    converters emit the findings. Each plant code of ``records`` holds a list of
    override dicts in file order::

        {"type": str, "month": int, "year": int | None,
         "period": "PRE" | "POS" | None, "value": float}

    A VAZMINT record may mark its year field ``PRE`` (pre-study period) or
    ``POS`` (post-study period); it then carries ``year=None`` and that
    ``period``. A VAZMINT record with no month, or with neither a year nor a
    marker, is skipped and listed in ``undated``.

    For CFUGA/CMONT the ``"value"`` field is the level in metres.  For
    TURBMINT/TURBMAXT it is the turbined flow in m³/s and for VAZMINT/VAZMAXT
    the outflow in m³/s.  For VMAXT/VMINT it is the volume as stored in the record, with a
    ``"unit"`` key saying how to read it: ``"h"`` (hm³) or ``"%"`` (percent of
    the useful volume); a record with no recognisable unit is taken as ``"%"``
    and listed in ``unit_unknown``.

    Parameters
    ----------
    confhd_codes:
        List of plant codes present in the study (from confhd.dat).  Records
        for plants not in this list are excluded.
    """
    confhd_set = set(confhd_codes)
    result: dict[int, list[dict]] = {}

    undated: list[tuple[int, str, str]] = []
    unit_unknown: list[tuple[int, str, str, str]] = []

    for code, name, records in blocks.kept:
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

    return TemporalOverrides(result, tuple(undated), tuple(unit_unknown))


def _extract_temporal_overrides(
    case: NewaveCase, confhd_codes: list[int]
) -> dict[int, list[dict]]:
    """:func:`temporal_overrides` over the blocks of *case*, emitting the gate's
    findings and the records'; an empty dict when the case has no ``modif.dat``."""
    found = modif_plant_blocks(case)
    _emit_modif_findings(found)
    if case.modif is None:
        _LOG.debug("MODIF.DAT not found; no temporal overrides extracted.")
        return {}

    extracted = temporal_overrides(found, confhd_codes)
    if extracted.undated:
        emit(
            Diagnostic(
                code="modif-temporal-override-undated",
                severity=Severity.WARNING,
                category="Cadastro overrides",
                title=f"Dated modif.dat records without a date ({len(extracted.undated)})",
                summary=(
                    "The listed dated modif.dat records have no month, or "
                    "neither a year nor a PRE/POS marker, so the conversion "
                    "leaves them out and the case keeps the values they would "
                    "change."
                ),
                table=DiagnosticTable(
                    columns=["Code", "Name", "Record"],
                    rows=[list(record) for record in extracted.undated],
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
        extracted.unit_unknown,
        "a percentage of the useful volume",
    )

    return extracted.records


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
            sid = max(horizon.stage_of(yr, mo), 0)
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

    seasonalize = PostStudyFlags.from_dger(case.dger).cfuga_cmont

    def levels(kind: str) -> list[float | None]:
        by_stage = seasonal_step_function(
            [
                (int(o["year"]), int(o["month"]), float(o["value"]))
                for o in drop_overrides
                if o["type"] == kind
            ],
            float,
            seasonalize=seasonalize,
            horizon=case.horizon,
        )
        return [by_stage.get(stage_id) for stage_id in range(total_stages)]

    return list(zip(levels("CFUGA"), levels("CMONT"), strict=True))
