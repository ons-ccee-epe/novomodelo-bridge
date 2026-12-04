"""Energy-contract reading for the source model (``CI``/``CE`` registers).

The source model declares external energy contracts in two field-identical
register families: ``CI`` (import — energy flows into the system) and
``CE`` (export — energy flows out). This module turns both into a
structured, deterministically-id'd :class:`Contract` model — the input
every downstream emitter consumes. ``custo`` stays raw and unsigned here;
the export sign convention and any ``fator_perdas`` diagnostics are later
concerns, not this reader's.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.decomp.temporal import hours_weighted
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from collections.abc import Sequence

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_LOG = logging.getLogger(__name__)

_DADGER = "dadger.rvN"

_LOWER_LIMIT_COLUMN = re.compile(r"^limite_inferior_\d+$")
_UPPER_LIMIT_COLUMN = re.compile(r"^limite_superior_\d+$")


@dataclass(frozen=True)
class ContractStage:
    """One stage's per-block bounds, cost, and loss factor for a contract."""

    min_mw: list[float]
    max_mw: list[float]
    custo: list[float]
    loss_factor: float | None


@dataclass(frozen=True)
class Contract:
    """A deterministically-id'd energy contract (``CI``/``CE``)."""

    id: int
    kind: str
    numero: int
    name: str
    bus_code: int
    stages: list[ContractStage]


def register_label(kind: str) -> str:
    """The dadger register, ``CI`` or ``CE``, a contract of *kind* comes from."""
    return "CI" if kind == "import" else "CE"


def _is_placeholder_row(row: pd.Series) -> bool:
    """A blank-name row whose limits are all zero/NaN is a placeholder.

    Some decks carry a leftover ``CI``/``CE`` row with no real contract
    behind it — a blank name and every bound at zero. A blank-name row
    with a genuinely non-zero bound is still a real contract; only its
    name gets synthesized.
    """
    if str(row["nome_contrato"]).strip():
        return False
    limit_columns = [
        column
        for column in row.index
        if _LOWER_LIMIT_COLUMN.match(column) or _UPPER_LIMIT_COLUMN.match(column)
    ]
    return all(
        pd.isna(row[column]) or float(row[column]) == 0.0 for column in limit_columns
    )


class _ContractRegisters(Protocol):
    def ci(self, *, df: bool) -> object: ...

    def ce(self, *, df: bool) -> object: ...


def read_contracts(
    dadger: _ContractRegisters,
    calendar: Sequence[OperativeStage],
) -> list[Contract]:
    """Read ``CI``/``CE`` into a deterministic, densely-id'd contract list.

    Declared per-stage block values are forward-filled over the calendar
    (stage 1 mandatory); a blank-name, all-zero-bound row is a placeholder
    and is skipped entirely. Contracts get dense ids by sorting on
    ``(kind, numero)`` — imports before exports.

    Raises:
        FieldParseError: a ``numero`` is declared by both a ``CI`` and a
            ``CE`` record; the source model numbers the two families in one
            index and rejects such a deck.
    """
    declared: dict[tuple[str, int], dict] = {}
    for kind, frame in (
        ("import", as_frame(dadger.ci(df=True))),
        ("export", as_frame(dadger.ce(df=True))),
    ):
        if frame is None or frame.empty:
            continue
        register = register_label(kind)
        for _, row in frame.iterrows():
            if _is_placeholder_row(row):
                continue

            numero = int(row["numero_contrato"])
            declared_stage = int(row["estagio"])
            stage_index = declared_stage - 1
            if not 0 <= stage_index < len(calendar):
                raise ValueError(
                    f"{register} {numero}: stage {declared_stage} outside "
                    f"the calendar (1..{len(calendar)})"
                )
            n_blocks = len(calendar[stage_index].block_hours)

            def _blocks(
                prefix: str, row: pd.Series = row, n: int = n_blocks
            ) -> list[float]:
                return [
                    0.0
                    if pd.isna(row[f"{prefix}_{k}"])
                    else float(row[f"{prefix}_{k}"])
                    for k in range(1, n + 1)
                ]

            name = str(row["nome_contrato"]).strip()
            entry = declared.setdefault(
                (kind, numero),
                {
                    "register": register,
                    "name": name,
                    "bus_code": int(row["codigo_submercado"]),
                    "declared": {},
                },
            )
            fator_perdas = row["fator_perdas"]
            entry["declared"][stage_index] = ContractStage(
                min_mw=_blocks("limite_inferior"),
                max_mw=_blocks("limite_superior"),
                custo=_blocks("custo"),
                loss_factor=None if pd.isna(fator_perdas) else float(fator_perdas),
            )

    shared = sorted(
        {n for k, n in declared if k == "import"}
        & {n for k, n in declared if k == "export"}
    )
    if shared:
        raise FieldParseError(
            f"{_DADGER} gives contract {'numbers' if len(shared) > 1 else 'number'} "
            f"{', '.join(map(str, shared))} to both a CI and a CE record; the "
            "source model numbers CI and CE contracts in one index and rejects "
            "such a deck. Give each number to either CI or CE records, not both.",
            path=_DADGER,
            field="CI/CE numero_contrato",
        )

    provisional: list[dict] = []
    for (kind, numero), entry in declared.items():
        register = entry["register"]
        per_stage: dict[int, ContractStage] = entry["declared"]
        if 0 not in per_stage:
            raise ValueError(
                f"{register} {numero} does not declare stage 1; "
                "sparse-stage inheritance has no base"
            )
        dense: list[ContractStage] = []
        for stage in calendar:
            dense.append(
                per_stage[stage.index] if stage.index in per_stage else dense[-1]
            )
        name = entry["name"] or f"{register} {numero}"
        provisional.append(
            {
                "kind": kind,
                "numero": numero,
                "name": name,
                "bus_code": entry["bus_code"],
                "stages": dense,
            }
        )

    provisional.sort(key=lambda c: (0 if c["kind"] == "import" else 1, c["numero"]))
    return [
        Contract(
            id=position,
            kind=c["kind"],
            numero=c["numero"],
            name=c["name"],
            bus_code=c["bus_code"],
            stages=c["stages"],
        )
        for position, c in enumerate(provisional)
    ]


def warn_nonnull_loss_factor(contracts: Sequence[Contract]) -> None:
    """WARN (never fold, never reject) on a non-null, non-zero ``fator_perdas``.

    novomodelo's ``energy_contracts`` entity has no loss-factor field, so the
    source model's per-stage ``fator_perdas`` is intentionally excluded from
    every emitted number (``price_per_mwh``, ``limits``). A deck that
    declares one anyway is not an error — it is a WARNING, and the WARNING
    is the record; nothing is folded and the deck is never rejected. A
    declared ``0.0`` is treated the same as ``None`` (the expected case) and
    does not trigger this.
    """
    offenders: list[tuple[int, str, float]] = []
    for contract in contracts:
        non_null_non_zero = [
            stage.loss_factor
            for stage in contract.stages
            if stage.loss_factor is not None and stage.loss_factor != 0.0
        ]
        if non_null_non_zero:
            offenders.append((contract.numero, contract.name, max(non_null_non_zero)))

    if not offenders:
        return

    dx.emit(
        dx.Diagnostic(
            code="contract-loss-factor-unmapped",
            severity=dx.Severity.WARNING,
            category="Energy contracts",
            title=f"Contract loss factors not converted ({len(offenders)})",
            summary=(
                "The listed CI and CE contracts give a loss factor, which a "
                "novomodelo energy contract cannot hold. The conversion leaves "
                "it out of their prices and limits, so each contract delivers "
                "and costs as if it had no losses."
            ),
            table=dx.DiagnosticTable(
                columns=["Code", "Name", "Loss factor (%)"],
                rows=[
                    [numero, name, round(value, 3)] for numero, name, value in offenders
                ],
                justify=["right", "left", "right"],
            ),
        ),
        logger=_LOG,
    )


def _signed_price(custo: float, kind: str) -> float:
    """Export revenue is negative; import cost stays positive."""
    return -custo if kind == "export" else custo


def convert_energy_contracts(
    case: DecompCase,
    id_map: DecompIdMap,
    *,
    contracts: Sequence[Contract],
) -> dict:
    """Build ``energy_contracts.json`` from ``CI``/``CE`` (stage-1 base values).

    Every contract is emitted always-active — ``entry_stage_id`` and
    ``exit_stage_id`` are omitted, matching the schema's null default and the
    d41 import-contract shape. Total over ``contracts``: an empty list yields
    an empty ``"contracts"`` array without raising.
    """
    op_date = case.start_date.isoformat()
    first = case.calendar[0]

    out: list[dict] = []
    for c in contracts:
        base = c.stages[0]
        out.append(
            {
                "id": c.id,
                "name": c.name,
                "operational_start_date": op_date,
                "bus_id": id_map.bus_id(c.bus_code),
                "type": c.kind,
                "price_per_mwh": _signed_price(
                    hours_weighted(base.custo, first), c.kind
                ),
                "limits": {
                    "min_mw": hours_weighted(base.min_mw, first),
                    "max_mw": hours_weighted(base.max_mw, first),
                },
            }
        )
    return {
        "$schema": novomodelo_schemas.schema_url_for("system/energy_contracts.json"),
        "contracts": out,
    }


_CONTRACT_BOUNDS_SCHEMA = pa.schema(
    [
        pa.field("contract_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("min_mw", pa.float64(), nullable=True),
        pa.field("max_mw", pa.float64(), nullable=True),
        pa.field("price_per_mwh", pa.float64(), nullable=True),
        pa.field("block_id", pa.int32(), nullable=True),
    ]
)


def convert_contract_bounds(
    case: DecompCase,
    *,
    contracts: Sequence[Contract],
) -> pa.Table:
    """Contract bounds: a stage-level base row plus sparse per-block overrides.

    Every ``(contract, stage)`` gets a base row (``block_id = None``) carrying
    the hours-weighted ``min_mw``/``max_mw`` and the signed hours-weighted
    ``price_per_mwh``. All three value columns are block-eligible (contract
    price legitimately varies per block), and the uniformity test spans
    ``min_mw``, ``max_mw`` *and* the signed per-block price jointly — whereas
    ``convert_thermal_bounds`` tests thermal cost apart from the generation
    bounds. Where the stage is not uniform across all three, one override row
    per block is emitted carrying that block's exact ``min_mw``/``max_mw`` and
    signed ``price_per_mwh``.
    """
    calendar = case.calendar
    contract_ids: list[int] = []
    stage_ids: list[int] = []
    mins: list[float] = []
    maxs: list[float] = []
    prices: list[float] = []
    block_ids: list[int | None] = []

    for c in contracts:
        for stage in calendar:
            sv = c.stages[stage.index]
            priced = [_signed_price(x, c.kind) for x in sv.custo]

            contract_ids.append(c.id)
            stage_ids.append(stage.index)
            mins.append(hours_weighted(sv.min_mw, stage))
            maxs.append(hours_weighted(sv.max_mw, stage))
            prices.append(_signed_price(hours_weighted(sv.custo, stage), c.kind))
            block_ids.append(None)

            uniform = (
                all(m == sv.min_mw[0] for m in sv.min_mw)
                and all(m == sv.max_mw[0] for m in sv.max_mw)
                and all(p == priced[0] for p in priced)
            )
            if not uniform:
                for b in range(len(sv.max_mw)):
                    contract_ids.append(c.id)
                    stage_ids.append(stage.index)
                    mins.append(sv.min_mw[b])
                    maxs.append(sv.max_mw[b])
                    prices.append(priced[b])
                    block_ids.append(b)

    return pa.table(
        {
            "contract_id": pa.array(contract_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "min_mw": pa.array(mins, type=pa.float64()),
            "max_mw": pa.array(maxs, type=pa.float64()),
            "price_per_mwh": pa.array(prices, type=pa.float64()),
            "block_id": pa.array(block_ids, type=pa.int32()),
        },
        schema=_CONTRACT_BOUNDS_SCHEMA,
    )
