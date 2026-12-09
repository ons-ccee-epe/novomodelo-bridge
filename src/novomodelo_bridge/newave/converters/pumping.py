"""Pumping station converter for the NEWAVE track."""

from __future__ import annotations

import bisect
import logging
from datetime import date
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd
import pyarrow as pa

from novomodelo_bridge.core.bound_schemas import PUMPING_BOUNDS_SCHEMA
from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.core.errors import SourceFileError
from novomodelo_bridge.core.pandas_utils import as_frame
from novomodelo_bridge.core.repeated_codes import refuse_repeated_codes
from novomodelo_bridge.newave.horizon import stage_dates_for
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas

if TYPE_CHECKING:
    from novomodelo_bridge.newave.case import NewaveCase
    from novomodelo_bridge.newave.id_map import NewaveIdMap

_LOG = logging.getLogger(__name__)


class PumpingInputs(NamedTuple):
    """Validated pumping input data ready for conversion."""

    stations: pd.DataFrame
    limits: pd.DataFrame


def read_pumping_inputs(case: NewaveCase) -> PumpingInputs | None:
    """Read and validate pumping data from LIBS files.

    Returns ``None`` when the switch is off or the estacao_bombeamento file is
    absent. Raises :class:`SourceFileError` on validation failures and
    :class:`FieldParseError` when two stations share a ``codigo_estacao``.
    """
    if not case.switches.bombeamento.on:
        return None
    reader = case.estacao_bombeamento
    if reader is None:
        return None

    stations_df = as_frame(reader.estacao_bombeamento(df=True))
    if stations_df is None or stations_df.empty:
        return None

    refuse_repeated_codes(
        (int(code) for code in stations_df["codigo_estacao"]),
        path="estacao-bombeamento.csv",
        field="codigo_estacao",
        entity="pumping station",
    )

    # Validate submercado mapping
    submercado_reader = case.estacao_bombeamento_submercado
    if submercado_reader is None:
        raise SourceFileError(
            "Pumping stations defined but submercado file missing",
            path="indices.csv",
            field="ESTACAO-BOMBEAMENTO-SUBMERCADO",
        )
    submercado_df = as_frame(submercado_reader.estacao_bombeamento_submercado(df=True))
    if submercado_df is None or submercado_df.empty:
        raise SourceFileError(
            "Pumping submercado file empty",
            path="estacao-bombeamento-submercado.csv",
            field="codigo_estacao",
        )

    # Each station must have exactly one submercado row
    for code in stations_df["codigo_estacao"]:
        rows = submercado_df[submercado_df["codigo_estacao"] == code]
        if len(rows) == 0:
            raise SourceFileError(
                f"Station {code} has no submercado assignment",
                path="estacao-bombeamento-submercado.csv",
                field="codigo_estacao",
            )
        if len(rows) > 1:
            raise SourceFileError(
                f"Station {code} has multiple submercado assignments",
                path="estacao-bombeamento-submercado.csv",
                field="codigo_estacao",
            )

    # Validate hydro codes exist in confhd
    confhd_codes = set(case.hydro_plants["codigo_usina"])
    for col in ("codigo_usina_origem", "codigo_usina_destino"):
        for code in stations_df[col]:
            if int(code) not in confhd_codes:
                raise SourceFileError(
                    f"Station references unknown hydro {code}",
                    path="estacao-bombeamento.csv",
                    field=col,
                )

    # Join submercado
    merged = stations_df.merge(
        submercado_df[["codigo_estacao", "codigo_submercado"]],
        on="codigo_estacao",
    )

    # Get limits
    limits_df = as_frame(reader.estacao_bombeamento_limites_periodo_patamar(df=True))
    if limits_df is None:
        limits_df = pd.DataFrame()

    return PumpingInputs(stations=merged, limits=limits_df)


def pumping_station_id_map(inputs: PumpingInputs) -> dict[int, int]:
    """The id of each pumping station by its ``codigo_estacao``: the code
    itself, so a station's id does not depend on the other stations."""
    codes = sorted(int(c) for c in inputs.stations["codigo_estacao"])
    return {code: code for code in codes}


def convert_pumping_stations(
    case: NewaveCase,
    id_map: NewaveIdMap,
    inputs: PumpingInputs | None,
    station_ids: dict[int, int],
) -> dict:
    """Generate system/pumping_stations.json dict.

    Returns empty stations list when inputs is None.
    """
    if inputs is None:
        return {
            "$schema": novomodelo_schemas.schema_url_for(
                "system/pumping_stations.json"
            ),
            "pumping_stations": [],
        }

    op_date = date(case.horizon.start_year, case.horizon.start_month, 1).isoformat()
    stations: list[dict] = []

    for _, row in inputs.stations.sort_values("codigo_estacao").iterrows():
        code = int(row["codigo_estacao"])
        name = str(row["nome_estacao"]).strip()
        source = int(row["codigo_usina_origem"])
        destination = int(row["codigo_usina_destino"])
        stations.append(
            {
                "id": station_ids[code],
                "name": name,
                "operational_start_date": op_date,
                "bus_id": id_map.bus_id(int(row["codigo_submercado"])),
                "source_hydro_id": id_map.hydro_id(source),
                "destination_hydro_id": id_map.hydro_id(destination),
                "consumption_mw_per_m3s": float(row["consumo_estacao"]),
                "flow": {
                    "min_m3s": 0.0,
                    "max_m3s": float(row["bombeamento_maximo"]),
                },
            }
        )

    emit(
        Diagnostic(
            code="pumping-stations-converted",
            severity=Severity.INFO,
            category="Pumped storage",
            title=f"Pumping stations converted ({len(stations)})",
            summary=(
                "The case has the listed pumping stations of "
                "estacao-bombeamento.csv. The plants they pump from and into "
                "stay in the case even when they are fictitious."
            ),
            table=DiagnosticTable(
                columns=["Code", "Name", "From plant", "To plant", "Subsystem"],
                rows=[
                    [
                        int(row["codigo_estacao"]),
                        str(row["nome_estacao"]).strip(),
                        int(row["codigo_usina_origem"]),
                        int(row["codigo_usina_destino"]),
                        int(row["codigo_submercado"]),
                    ]
                    for _, row in inputs.stations.sort_values(
                        "codigo_estacao"
                    ).iterrows()
                ],
                justify=["right", "left", "right", "right", "right"],
            ),
        ),
        logger=_LOG,
    )

    return {
        "$schema": novomodelo_schemas.schema_url_for("system/pumping_stations.json"),
        "pumping_stations": stations,
    }


def _covers(start: date, end: date | None, stage_date: date) -> bool:
    return start <= stage_date and (end is None or stage_date <= end)


def convert_pumping_bounds(
    case: NewaveCase,
    inputs: PumpingInputs | None,
    station_ids: dict[int, int],
) -> pa.Table | None:
    """The ``constraints/pumping_bounds.parquet`` table: each limit row bounds the
    stages its ``data_inicio`` to ``data_fim`` covers (to the horizon's end
    without an end), and from the cutoff of a horizon that differs from the deck's
    each stage takes the limits of
    :meth:`~novomodelo_bridge.newave.horizon.StudyHorizon.bound_source_stage`.
    ``None`` when *inputs* is ``None`` or no row bounds a stage.
    """
    if inputs is None or inputs.limits.empty:
        return None

    horizon = case.horizon
    cutoff = horizon.cutoff_stage
    stage_dates: list[date] = stage_dates_for(horizon)
    n_blocks = case.patamar.numero_patamares or 1

    kept: list[tuple[tuple[int, int], date, date | None, dict[str, float]]] = []
    for _, limit_row in inputs.limits.iterrows():
        code = int(limit_row["codigo_estacao"])
        if code not in station_ids:
            continue

        station_id = station_ids[code]
        patamar = int(limit_row["patamar"])

        if patamar < 1 or patamar > n_blocks:
            raise SourceFileError(
                f"Station {code} limit has invalid patamar {patamar} "
                f"(expected 1..{n_blocks})",
                path="estacao-bombeamento.csv",
                field="patamar",
            )
        block_id = patamar - 1

        start_dt = limit_row["data_inicio"]
        end_dt = limit_row["data_fim"]

        # Convert Timestamps to date for comparison with stage_date
        start_date = start_dt.date() if hasattr(start_dt, "date") else start_dt
        end_date = end_dt.date() if hasattr(end_dt, "date") else end_dt

        kept.append(
            (
                (station_id, block_id),
                start_date,
                None if pd.isna(end_date) else end_date,
                {
                    "pumping_station_id": station_id,
                    "block_id": block_id,
                    "min_m3s": float(limit_row["limite_inferior"]),
                    "max_m3s": float(limit_row["limite_superior"]),
                },
            )
        )

    covered: dict[tuple[int, int], set[int]] = {}
    for key, start_date, end_date, _ in kept:
        covered.setdefault(key, set()).update(
            stage_id
            for stage_id in range(min(cutoff, len(stage_dates)))
            if _covers(start_date, end_date, stage_dates[stage_id])
        )
    in_force = {key: frozenset(stages) for key, stages in covered.items()}

    rows: list[dict] = []
    for key, start_date, end_date, limits in kept:
        reaches = (
            end_date is None
            or cutoff >= len(stage_dates)
            or stage_dates[cutoff] <= end_date
        )
        entry = (
            bisect.bisect_left(stage_dates, start_date) if end_date is None else None
        )
        for stage_id in range(len(stage_dates)):
            source = horizon.bound_source_stage(
                stage_id, in_force[key], reaches_cutoff=reaches, entry=entry
            )
            if source is None or not _covers(start_date, end_date, stage_dates[source]):
                continue
            rows.append({**limits, "stage_id": stage_id})

    if not rows:
        return None

    rows.sort(key=lambda r: (r["pumping_station_id"], r["stage_id"], r["block_id"]))
    return pa.Table.from_pylist(rows, schema=PUMPING_BOUNDS_SCHEMA)
