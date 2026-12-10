"""The inflow indicators file the dashboard writes beside its HTML.

One zstd Parquet file of :data:`INFLOW_INDICATORS_ARROW_SCHEMA`; the settings
the table was computed under travel as JSON in the file metadata under
:data:`METADATA_KEY`.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pyarrow.parquet as pq

from novomodelo_bridge.core.errors import OutputWriteError
from novomodelo_bridge.dashboard.inflow_quality import InflowQualityData
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_ARROW_SCHEMA,
    METADATA_KEY,
    validate_indicator_table,
)

logger = logging.getLogger(__name__)


def inflow_indicators_path(output_path: Path) -> Path:
    """The indicators file of the dashboard written to *output_path*:
    ``<stem>_inflow_indicators.parquet`` in the same directory."""
    return output_path.with_name(f"{output_path.stem}_inflow_indicators.parquet")


def write_inflow_indicators(data: InflowQualityData, path: Path) -> None:
    """Write the table and header of *data* to *path*, replacing any file there.

    The file is written beside *path* as ``<name>.partial`` and renamed over
    it, so a reader sees the old file or the new one, never a part of one; the
    ``.partial`` is removed on any failure. A table with no rows is written
    too. The schema version of the header follows the policy stated at
    :data:`novomodelo_bridge.novomodelo.inflow_indicators_schema.SCHEMA_VERSION`.

    Raises:
        IndicatorTableError: when ``data.table`` breaks the indicator schema;
            nothing is written.
        OutputWriteError: *path* could not be written.
    """
    validate_indicator_table(data.table)
    table = data.table.to_arrow().cast(INFLOW_INDICATORS_ARROW_SCHEMA)
    table = table.replace_schema_metadata(
        {METADATA_KEY: json.dumps(data.header, sort_keys=True)}
    )
    temporary = path.with_name(path.name + ".partial")
    logger.info("Writing inflow indicators to %s", path)
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, path)
    except OSError as exc:
        raise OutputWriteError(
            f"The inflow indicators file could not be written ({exc.strerror or exc}).",
            path=str(path),
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
