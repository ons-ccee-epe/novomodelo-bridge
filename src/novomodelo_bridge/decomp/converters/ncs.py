"""Small-plant and renewable-park conversion for DECOMP-like decks (NCS).

``PQ`` records carry the non-simulated generation netted from load — one
series per (subsystem, name), with per-block MW declared sparsely by stage
(a stage inherits the last declared one). Each series becomes one
non-controllable source on its subsystem's bus, emitted through the proven
deterministic NCS path:

- registry entry with ``allow_curtailment``: ``false`` for ``PQ`` (netted
  from load at the source — must-run, pinning dispatch to availability);
  a renewable park follows its ``PEE-CONFIG-PER`` operating state, where
  ``centralizado`` may be curtailed below its availability and any other
  state, or none, is must-run;
- ``non_controllable_stats``: ``mean`` = availability fraction
  (energy-weighted stage mean / ``max_generation_mw``), ``std = 0``;
- ``non_controllable_factors``: ``factor_b = MW_b / stage_mean`` with the
  ``Σ f_b·h_b = H`` invariant asserted.

NCS ids are assigned by sorted (subsystem code, name); the renewable
equivalent parks of the ``renovaveis`` file append after the ``PQ`` series
in this same id space, sorted by park code.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
    format_stage_ranges,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.tolerances import relative_tolerance
from novomodelo_bridge.decomp.temporal import hours_weighted
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from collections.abc import Sequence

    from idecomp.decomp import Dadger
    from idecomp.libs import Renovaveis

    from novomodelo_bridge.decomp.case import DecompCase
    from novomodelo_bridge.decomp.id_map import DecompIdMap
    from novomodelo_bridge.decomp.temporal import OperativeStage

_INVARIANT_RTOL = 1e-9
# TRACKED NOVOMODELO-GAP WORKAROUND (C1, the novomodelo repository's
# conversion-found-improvements registry): the schema requires factors > 0,
# but a zero-generation block (solar at the light patamar) is real data.
# Remove the clamp when factor >= 0 is accepted.
_MIN_FACTOR = 1e-9

_LOG = logging.getLogger(__name__)

_NCS_STATS_SCHEMA = pa.schema(
    [
        pa.field("ncs_id", pa.int32()),
        pa.field("stage_id", pa.int32()),
        pa.field("mean", pa.float64()),
        pa.field("std", pa.float64()),
    ]
)


@dataclass(frozen=True)
class _PqSeries:
    """One ``PQ`` series with its dense per-stage block generation."""

    ncs_id: int
    name: str
    bus_id: int
    per_stage_blocks: tuple[tuple[float, ...], ...]
    allow_curtailment: bool

    @property
    def max_generation_mw(self) -> float:
        return max(
            (mw for blocks in self.per_stage_blocks for mw in blocks),
            default=0.0,
        )


def pq_block_generation(
    dadger: Dadger,
    calendar: Sequence[OperativeStage],
) -> dict[tuple[int, str], tuple[tuple[float, ...], ...]]:
    """Per-stage block generation (MW) of every ``PQ`` series, keyed by
    (subsystem code, name) and sorted by that key.

    Declared stages inherit forward (a stage without a record repeats the
    last declared one); stage 1 must be declared. A generation no record
    gives, or a blank one, reads 0.0.
    """
    pq = as_frame(dadger.pq(df=True))
    if pq is None or pq.empty:
        return {}

    declared: dict[tuple[int, str], dict[int, tuple[float, ...]]] = {}
    for _, row in pq.iterrows():
        stage_index = int(row["estagio"]) - 1
        if not 0 <= stage_index < len(calendar):
            raise ValueError(
                f"PQ stage {int(row['estagio'])} outside the calendar "
                f"(1..{len(calendar)})"
            )
        n_blocks = len(calendar[stage_index].block_hours)
        cells = (row.get(f"geracao_{k}") for k in range(1, n_blocks + 1))
        values = tuple(0.0 if pd.isna(cell) else float(cell) for cell in cells)
        key = (int(row["codigo_submercado"]), str(row["nome"]).strip())
        declared.setdefault(key, {})[stage_index] = values

    generation: dict[tuple[int, str], tuple[tuple[float, ...], ...]] = {}
    for key, stages in sorted(declared.items()):
        sub_code, name = key
        if 0 not in stages:
            raise ValueError(
                f"PQ series {name!r} (subsystem {sub_code}) does not declare "
                "stage 1; sparse-stage inheritance has no base"
            )
        dense: list[tuple[float, ...]] = []
        for stage in calendar:
            dense.append(stages.get(stage.index, dense[-1] if dense else ()))
        generation[key] = tuple(dense)
    return generation


def _pq_series(
    dadger: Dadger,
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
) -> list[_PqSeries]:
    """``PQ`` series as must-run NCS, ids in :func:`pq_block_generation`'s
    (subsystem, name) order."""
    return [
        _PqSeries(
            ncs_id=ncs_id,
            name=f"{name}_{sub_code}",
            bus_id=id_map.bus_id(sub_code),
            per_stage_blocks=per_stage_blocks,
            allow_curtailment=False,
        )
        for ncs_id, ((sub_code, name), per_stage_blocks) in enumerate(
            pq_block_generation(dadger, calendar).items()
        )
    ]


def convert_non_controllable_sources(
    case: DecompCase,
    id_map: DecompIdMap,
) -> dict:
    """Build ``non_controllable_sources.json`` (``PQ`` + renewable parks)."""
    series, findings = _all_series(case.dadger, id_map, case.calendar, case.renovaveis)
    for finding in findings:
        emit(finding, logger=_LOG)
    op_date = case.start_date.isoformat()
    entries = [
        {
            "id": s.ncs_id,
            "name": s.name,
            "operational_start_date": op_date,
            "bus_id": s.bus_id,
            "max_generation_mw": s.max_generation_mw,
            "allow_curtailment": s.allow_curtailment,
        }
        for s in series
    ]
    return {
        "$schema": novomodelo_schemas.schema_url_for(
            "system/non_controllable_sources.json"
        ),
        "non_controllable_sources": entries,
    }


def convert_ncs_stats(
    case: DecompCase,
    id_map: DecompIdMap,
) -> pa.Table:
    """Build ``non_controllable_stats`` rows: availability fraction, std 0."""
    calendar = case.calendar
    ncs_ids: list[int] = []
    stage_ids: list[int] = []
    means: list[float] = []
    series, _ = _all_series(case.dadger, id_map, calendar, case.renovaveis)
    for s in series:
        max_gen = s.max_generation_mw
        for stage in calendar:
            mean_mw = hours_weighted(s.per_stage_blocks[stage.index], stage)
            ncs_ids.append(s.ncs_id)
            stage_ids.append(stage.index)
            # TRACKED NOVOMODELO-GAP WORKAROUND (C2): the [0, 1] bound rejects
            # 1 + ulp when the stage mean IS the maximum; clamp until the
            # load-side check tolerates it.
            means.append(0.0 if max_gen == 0.0 else min(mean_mw / max_gen, 1.0))

    return pa.table(
        {
            "ncs_id": pa.array(ncs_ids, type=pa.int32()),
            "stage_id": pa.array(stage_ids, type=pa.int32()),
            "mean": pa.array(means, type=pa.float64()),
            "std": pa.array([0.0] * len(means), type=pa.float64()),
        },
        schema=_NCS_STATS_SCHEMA,
    )


def convert_ncs_factors(
    case: DecompCase,
    id_map: DecompIdMap,
) -> dict:
    """Build ``non_controllable_factors.json`` block shapes per (ncs, stage).

    Entries exist only where the stage mean is positive; factors of a zero
    mean are undefined and deliberately absent. A zero block under a
    positive mean (a solar series' light block, say) is clamped to a tiny
    positive factor — the schema requires factors > 0, and under must-run
    pinning the resulting availability is numerically zero anyway.
    """
    calendar = case.calendar
    entries: list[dict] = []
    clamped_stages: dict[str, list[int]] = {}
    series, _ = _all_series(case.dadger, id_map, calendar, case.renovaveis)
    for s in series:
        for stage in calendar:
            blocks = s.per_stage_blocks[stage.index]
            mean_mw = hours_weighted(blocks, stage)
            if mean_mw == 0.0:
                continue
            raw_factors = [mw / mean_mw for mw in blocks]
            weighted = sum(
                f * hours
                for f, hours in zip(raw_factors, stage.block_hours, strict=True)
            )
            if abs(weighted - stage.total_hours) > _INVARIANT_RTOL * stage.total_hours:
                raise ValueError(
                    f"NCS {s.name} stage {stage.index}: block factors violate "
                    f"the hours invariant (Σ f·h = {weighted}, expected "
                    f"{stage.total_hours})"
                )
            factors = [max(factor, _MIN_FACTOR) for factor in raw_factors]
            if any(factor <= 0.0 for factor in raw_factors):
                clamped_stages.setdefault(s.name, []).append(stage.index)
            entries.append(
                {
                    "ncs_id": s.ncs_id,
                    "stage_id": stage.index,
                    "block_factors": [
                        {"block_id": b, "factor": factor}
                        for b, factor in enumerate(factors)
                    ],
                }
            )
    if clamped_stages:
        emit(_zero_factor_diagnostic(clamped_stages), logger=_LOG)
    return {
        "$schema": novomodelo_schemas.schema_url_for(
            "scenarios/non_controllable_factors.json"
        ),
        "non_controllable_factors": entries,
    }


def _zero_factor_diagnostic(clamped_stages: dict[str, list[int]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-ncs-zero-block-factor",
        severity=Severity.INFO,
        category="Renewable parks",
        title=(f"Non-controllable sources idle in some blocks ({len(clamped_stages)})"),
        summary=(
            "The listed sources generate nothing in some blocks of a stage "
            "with positive generation. The case requires every block factor to "
            f"be positive, so the conversion uses a factor of {_MIN_FACTOR:.0e} "
            "in those blocks, which keeps their generation there negligibly "
            "above DECOMP's zero."
        ),
        table=DiagnosticTable(
            columns=["Name", "Stages"],
            rows=[
                [name, format_stage_ranges(stages)]
                for name, stages in clamped_stages.items()
            ],
            caption="Stage ids are 0-based.",
        ),
    )


_PEE_GENERATION_KEY = ["codigo_pee", "estagio", "patamar"]
_PEE_GENERATION_COLUMNS = [*_PEE_GENERATION_KEY, "cenario", "geracao"]


def _non_empty_frame(accessor_result: object) -> pd.DataFrame | None:
    if isinstance(accessor_result, pd.DataFrame) and not accessor_result.empty:
        return accessor_result
    return None


def _repeated_pee_generation_diagnostic(
    keys: Sequence[tuple[int, int, int]],
) -> Diagnostic:
    return Diagnostic(
        code="decomp-pee-generation-repeated",
        severity=Severity.WARNING,
        category="Renewable parks",
        title=f"Repeated PEE-GER-PER-PAT generation rows ({len(keys)})",
        summary=(
            "The listed renewable parks have more than one PEE-GER-PER-PAT "
            "row for the same stage and patamar. The conversion keeps the "
            "last of them, so the park generates the last declared value."
        ),
        table=DiagnosticTable(
            columns=["Code", "Stage", "Block"],
            rows=[list(key) for key in keys],
            justify=["right", "right", "right"],
            caption="Stage and block ids are 0-based.",
        ),
        remediation=(
            "Keep one PEE-GER-PER-PAT row per park, stage and patamar in "
            "the renewable file."
        ),
    )


class _PeeRegisters(Protocol):
    def pee_cad(self, *, df: bool) -> object: ...

    def pee_subm(self, *, df: bool) -> object: ...

    def pee_ger_per_pat_cen(self, *, df: bool) -> object: ...

    def pee_ger_per_pat(self, *, df: bool) -> object: ...

    def pee_config_per(self, *, df: bool) -> object: ...


def _pee_generation_rows(
    renovaveis: _PeeRegisters,
) -> tuple[pd.DataFrame | None, list[tuple[int, int, int]]]:
    """Rows of both renewable generation cards, as
    ``codigo_pee, estagio, patamar, cenario, geracao``, with the 0-based
    ``(code, stage, block)`` keys of the ``PEE-GER-PER-PAT`` rows dropped for
    a later row on the same key.

    The single reader of the generation cards, so :func:`_sorted_pee_codes`
    and :func:`_pee_series` always see the same parks. The scenario-free
    ``PEE-GER-PER-PAT`` card enters as scenario 1. ``estagio_final`` is
    dropped: every row applies to its ``estagio`` only.

    The rows are ``None`` when neither card carries a row.

    Raises
    ------
    ValueError
        When a park is declared on both ``PEE-GER-PER-PAT-CEN`` and
        ``PEE-GER-PER-PAT``.
    """
    per_scenario = _non_empty_frame(renovaveis.pee_ger_per_pat_cen(df=True))
    deterministic = _non_empty_frame(renovaveis.pee_ger_per_pat(df=True))

    frames: list[pd.DataFrame] = []
    repeated_keys: list[tuple[int, int, int]] = []
    if per_scenario is not None:
        frames.append(per_scenario[_PEE_GENERATION_COLUMNS])
    if deterministic is not None:
        repeated = deterministic.duplicated(_PEE_GENERATION_KEY, keep="last")
        if repeated.any():
            repeated_keys = sorted(
                {
                    (int(r["codigo_pee"]), int(r["estagio"]) - 1, int(r["patamar"]) - 1)
                    for _, r in deterministic[repeated].iterrows()
                }
            )
            deterministic = deterministic[~repeated]
        frames.append(deterministic.assign(cenario=1)[_PEE_GENERATION_COLUMNS])

    if per_scenario is not None and deterministic is not None:
        on_both = sorted(
            int(code)
            for code in set(per_scenario["codigo_pee"])
            & set(deterministic["codigo_pee"])
        )
        if on_both:
            raise ValueError(
                "renewable parks declared on both PEE-GER-PER-PAT-CEN and "
                f"PEE-GER-PER-PAT: {on_both}; the generation source is ambiguous"
            )
    rows = pd.concat(frames, ignore_index=True) if frames else None
    return rows, repeated_keys


def _sorted_pee_codes(
    ger: pd.DataFrame, calendar: Sequence[OperativeStage]
) -> list[int]:
    """The ``codigo_pee`` of every park on a :func:`_pee_generation_rows` row
    *ger*, sorted — the ncs_id assignment order :func:`_pee_series` (the NCS
    series writer) and :func:`build_pee_ncs_id_map` (the public
    ``codigo_pee -> ncs_id`` map) share, so neither enumeration can drift from
    the other.

    Raises
    ------
    ValueError
        When a row's ``estagio`` falls outside *calendar*.
    """
    n_stages = len(calendar)
    codes: set[int] = set()
    for _, row in ger.iterrows():
        estagio = int(row["estagio"])
        if not 1 <= estagio <= n_stages:
            raise ValueError(
                f"renewable generation at stage {estagio} outside the "
                f"calendar (1..{n_stages})"
            )
        codes.add(int(row["codigo_pee"]))
    return sorted(codes)


def build_pee_ncs_id_map(
    case: DecompCase,
    id_map: DecompIdMap,
) -> dict[int, int]:
    """Public ``codigo_pee -> ncs_id`` map (the ``ncs_pee`` input of
    :func:`~novomodelo_bridge.decomp.converters.electrical_constraints.build_code_map`),
    sharing :func:`_pee_series`'s ordering via :func:`_sorted_pee_codes`.

    ``ncs_id`` continues the ``PQ`` series' id space (:func:`_pq_series`'s
    count is the offset), then :func:`_sorted_pee_codes`'s sorted-by-code
    order — the exact same two facts :func:`_pee_series` itself combines, so
    a park's id here always matches the id its own :class:`_PqSeries` gets.

    Returns ``{}`` when *renovaveis* is ``None`` or the deck declares no
    renewable parks: no ``PEE-CAD`` or no generation card at all, as
    :func:`_pee_series` converts none then.
    """
    renovaveis = case.renovaveis
    if renovaveis is None:
        return {}
    cad = as_frame(renovaveis.pee_cad(df=True))
    ger, _ = _pee_generation_rows(renovaveis)
    if cad is None or cad.empty or ger is None:
        return {}
    calendar = case.calendar
    first_ncs_id = len(_pq_series(case.dadger, id_map, calendar))
    sorted_codes = _sorted_pee_codes(ger, calendar)
    return {code: first_ncs_id + offset for offset, code in enumerate(sorted_codes)}


def _pee_series(
    renovaveis: _PeeRegisters,
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
    first_ncs_id: int,
) -> tuple[list[_PqSeries], list[Diagnostic]]:
    """Renewable equivalent parks as NCS series, appended after ``PQ``, with
    the WARNINGs their cards raise.

    ``PEE-GER-PER-PAT-CEN`` is scenario-indexed but current production
    fills it uniformly, so its scenarios collapse to one value per (park,
    stage, block); ``PEE-GER-PER-PAT`` carries that value directly.
    """
    cad = as_frame(renovaveis.pee_cad(df=True))
    subm = as_frame(renovaveis.pee_subm(df=True))
    ger, repeated = _pee_generation_rows(renovaveis)
    findings = [_repeated_pee_generation_diagnostic(repeated)] if repeated else []
    if cad is None or cad.empty or ger is None:
        return [], findings

    sorted_codes = _sorted_pee_codes(ger, calendar)
    ncs_id_by_code = {
        code: first_ncs_id + offset for offset, code in enumerate(sorted_codes)
    }

    names = {
        int(r["codigo_pee"]): str(r["nome_pee"]).strip() for _, r in cad.iterrows()
    }
    buses = (
        {}
        if subm is None
        else {
            int(r["codigo_pee"]): int(r["codigo_submercado"])
            for _, r in subm.iterrows()
        }
    )
    curtailable = _pee_curtailment_by_code(renovaveis)

    values: dict[tuple[int, int, int], dict[int, float]] = {}
    for _, row in ger.iterrows():
        estagio = int(row["estagio"])
        stage_index = estagio - 1
        if not 0 <= stage_index < len(calendar):
            raise ValueError(
                f"renewable generation at stage {estagio} outside the "
                f"calendar (1..{len(calendar)})"
            )
        key = (int(row["codigo_pee"]), stage_index, int(row["patamar"]) - 1)
        values.setdefault(key, {})[int(row["cenario"])] = float(row["geracao"])

    per_park: dict[int, dict[int, list[float]]] = {}
    spread_rows: list[list[object]] = []
    for (code, stage_index, block), by_scenario in sorted(values.items()):
        scenario_values = list(by_scenario.values())
        # The modal value is robust to a single mistyped scenario, where the
        # maximum would trust the outlier.
        representative = Counter(scenario_values).most_common(1)[0][0]
        spread = max(scenario_values) - min(scenario_values)
        if spread > relative_tolerance(representative):
            spread_rows.append(
                [
                    code,
                    names.get(code, ""),
                    stage_index,
                    block,
                    min(scenario_values),
                    max(scenario_values),
                    representative,
                ]
            )
        stage_blocks = per_park.setdefault(code, {}).setdefault(
            stage_index, [0.0] * len(calendar[stage_index].block_hours)
        )
        stage_blocks[block] = representative

    series: list[_PqSeries] = []
    without_state: list[int] = []
    for code in sorted_codes:
        stages = per_park[code]
        if 0 not in stages:
            raise ValueError(
                f"renewable park {code} does not declare stage 1; "
                "sparse-stage inheritance has no base"
            )
        dense: list[tuple[float, ...]] = []
        for stage in calendar:
            blocks = stages.get(stage.index)
            dense.append(tuple(blocks) if blocks else dense[-1])
        sub_code = buses.get(code)
        if sub_code is None:
            raise ValueError(f"renewable park {code} has no subsystem record")
        if code not in curtailable:
            without_state.append(code)
        series.append(
            _PqSeries(
                ncs_id=ncs_id_by_code[code],
                name=f"{names.get(code, f'PEE_{code}')}_{sub_code}",
                bus_id=id_map.bus_id(sub_code),
                per_stage_blocks=tuple(dense),
                allow_curtailment=curtailable.get(code, False),
            )
        )
    if without_state:
        findings.append(_pee_without_operating_state_diagnostic(without_state))
    if spread_rows:
        findings.append(_generation_spread_diagnostic(spread_rows))
    return series, findings


def _generation_spread_diagnostic(rows: list[list[object]]) -> Diagnostic:
    return Diagnostic(
        code="decomp-pee-generation-spread",
        severity=Severity.WARNING,
        category="Renewable parks",
        title=f"Renewable generation that differs between scenarios ({len(rows)})",
        summary=(
            "The listed parks declare a different PEE-GER-PER-PAT-CEN "
            "generation for some scenarios of a stage and block, but the case "
            "gives each stage and block one value, so the conversion uses the "
            "value most scenarios share, and the generation differs from "
            "DECOMP's in the other scenarios."
        ),
        table=DiagnosticTable(
            columns=[
                "Code",
                "Name",
                "Stage",
                "Block",
                "Min (MW)",
                "Max (MW)",
                "Used (MW)",
            ],
            rows=rows,
            justify=["right", "left", "right", "right", "right", "right", "right"],
            caption="Stage and block ids are 0-based.",
        ),
        remediation=(
            "Give every scenario of each listed stage and block the same "
            "PEE-GER-PER-PAT-CEN generation in the renewable file."
        ),
    )


_CURTAILABLE_OPERATING_STATE = "centralizado"


def _pee_curtailment_by_code(renovaveis: _PeeRegisters) -> dict[int, bool]:
    """``codigo_pee -> allow_curtailment`` from the ``PEE-CONFIG-PER`` card.

    Only ``centralizado`` may be curtailed. A park's declared state applies
    to every stage, so the card's period range is not read.

    Raises
    ------
    UnsupportedSourceError
        When a park declares more than one distinct state.
    """
    config = _non_empty_frame(renovaveis.pee_config_per(df=True))
    if config is None:
        return {}
    states: dict[int, set[str]] = {}
    for _, row in config.iterrows():
        state = str(row["estado_operacao"]).strip().lower()
        states.setdefault(int(row["codigo_pee"]), set()).add(state)
    curtailable: dict[int, bool] = {}
    for code, declared in states.items():
        if len(declared) > 1:
            # TRACKED NOVOMODELO-GAP (C39): novomodelo allows or forbids
            # curtailment once per source for the whole study. Remove when it
            # accepts a per-stage curtailment switch.
            raise UnsupportedSourceError(
                f"renovaveis.csv gives renewable park {code} more than one "
                f"PEE-CONFIG-PER operating state ({', '.join(sorted(declared))}). "
                "The case holds one operating state per park for the whole "
                "study, so give the park a single PEE-CONFIG-PER operating state.",
                path="renovaveis.csv",
                field="PEE-CONFIG-PER estado_operacao",
            )
        curtailable[code] = declared.pop() == _CURTAILABLE_OPERATING_STATE
    return curtailable


def _pee_without_operating_state_diagnostic(codes: Sequence[int]) -> Diagnostic:
    return Diagnostic(
        code="decomp-pee-operating-state-missing",
        severity=Severity.WARNING,
        category="Renewable parks",
        title=f"Renewable parks without an operating state ({len(codes)})",
        summary=(
            "The listed renewable parks have generation but no "
            "PEE-CONFIG-PER operating state. The conversion treats each as "
            "not curtailable, so it always generates its declared value."
        ),
        table=DiagnosticTable(columns=["Code"], rows=[[code] for code in codes]),
        remediation=(
            "Declare a PEE-CONFIG-PER operating state in the renewable file "
            "for each listed park whose generation may be curtailed."
        ),
    )


def _all_series(
    dadger: Dadger,
    id_map: DecompIdMap,
    calendar: Sequence[OperativeStage],
    renovaveis: Renovaveis | None,
) -> tuple[list[_PqSeries], list[Diagnostic]]:
    """Every NCS series with the renewable parks' WARNINGs, which
    :func:`convert_non_controllable_sources` alone raises, so each is raised
    once though three converters read the series."""
    series = _pq_series(dadger, id_map, calendar)
    if renovaveis is None:
        return series, []
    parks, findings = _pee_series(renovaveis, id_map, calendar, len(series))
    return [*series, *parks], findings
