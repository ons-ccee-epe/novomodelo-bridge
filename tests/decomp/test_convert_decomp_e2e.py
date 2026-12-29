"""End-to-end tests of the DECOMP conversion track on the committed mini deck.

Each test runs the real ``convert_decomp_case`` on ``tests/decks/decomp_mini/``
or an edited copy of it. The tests marked ``requires_novomodelo_python`` are
tier 2 (they need the ``novomodelo-python`` wheel, no solver binary): they also
run the real ``novomodelo.io.validate`` on the produced case, so a schema-shape
regression that makes converted output unloadable fails CI instead of passing
silently. The others are tier 1.

The tier-2 tests of a plant held at an ``AC`` level past its ``hidr.dat``
volume range take P. ESTRELA from the mini deck, held above its maximum volume,
and JIRAU from ``write_stage_level_findings_copy``, whose stage-3 ``COTVOL``
lies below its minimum volume.

DECOMP's FPHA planes and fitting grids for the plants with a dated ``AC
COTVOL`` are the excerpts under ``tests/fixtures/decomp_results_dated_cotvol/``:
the report header and those plants' rows of ``avl_cortesfpha_dec.rv2`` and
``eco_fpha_.rv2``, copied unedited from a DECOMP 33 run of the March 2026 RV2
PMO, whose plant data the mini deck carries.

DECOMP's FPHA planes and fitting grids for ``AC`` levels below the ``hidr.dat``
volume range are the excerpts under
``tests/fixtures/decomp_results_ac_levels_below_range/``: the report header and
JIRAU's and BELO MONTE's rows for periods 1 to 4 of ``avl_cortesfpha_dec.rv0``
and ``eco_fpha_.rv0``, copied unedited from a DECOMP 32.15.1 run of the October
2026 RV0 PMO, and compared with ``write_october_ac_levels_copy``.
"""

from __future__ import annotations

import json
import shutil
from calendar import monthrange
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from idecomp.decomp import Dadger, Vazoes

from novomodelo_bridge.comparators.decomp.readers import (
    read_avl_cortesfpha,
    read_eco_fpha,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core import emission_checks
from novomodelo_bridge.core.coupling_auxiliary import is_coupling_auxiliary
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.hydro_geometry import AREA_PLATEAU_HM3, order_breaks
from novomodelo_bridge.core.productivity import evaluate_cota
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters import bounds as bounds_conv
from novomodelo_bridge.decomp.converters.cadastro import (
    COTA_TOLERANCE_M,
    build_effective_cadastro,
    monthly_reference_volumes,
    plant_stage_volumes,
)
from novomodelo_bridge.decomp.converters.hydro import converted_initial_volumes
from novomodelo_bridge.decomp.converters.penalties import FICTITIOUS_EXCHANGE_FACTOR
from novomodelo_bridge.decomp.fcf.bootstrap import bootstrap_terminal_manifest
from novomodelo_bridge.decomp.fcf.coupling import (
    CouplingAuxiliary,
    read_complexo_components,
    resolve_couplings,
)
from novomodelo_bridge.decomp.fcf.importer import _patch_policy_boundary
from novomodelo_bridge.decomp.files import DecompFiles
from novomodelo_bridge.decomp.pipeline import FcfInputs, convert_decomp_case
from novomodelo_bridge.novomodelo.case_writer import (
    DEFAULT_FLOAT_DIGITS,
    CaseWriter,
    round_floats,
)
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_fpha_planes,
    read_novomodelo_hydro_block_operation,
)
from tests._fcf_fixtures import (
    make_boundary_cuts,
    make_cut_record,
    synthetic_roundtrip,
)
from tests.conftest import (
    DECOMP_MINI_DECK,
    FloatDigitsKwargs,
    case_json_floats,
    geometry_gaps,
    requires_bus_deficit_overrides,
    requires_novomodelo_python,
    requires_writer_binding,
    write_filling_overlay,
    write_october_ac_levels_copy,
    write_stage_level_findings_copy,
)
from tests.core.test_hydro_geometry import (
    _mirrored_area,
    _mirrored_area_slope,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from novomodelo_bridge.core.conversion import ConversionReport

#: A ``CI`` import contract 7 in submarket 1, and an ``FE`` line putting it into
#: ``RE 21`` with coefficient -0.5 (fixed-width columns per the DECOMP manual).
_CONTRACT_LINES = (
    "CI    7  1 IMPTEST       1       0  300     10.00"
    "    0  300     10.00    0  300     10.00",
    "FE   21   1     7   1       -0.500",
)

#: Stage-2 ``CT`` records: ANGRA 1 per-block bounds, ANGRA 2 uniform bounds, both differing CVUs.
_DIFFERING_CVU_ANCHOR = "CT   13   1   ANGRA 2    1   1350.1350.     20.121350.1350.     20.121350.1350.     20.12"
_DIFFERING_CVU_LINES = (
    "CT    1   1   ANGRA 1    2   500.0500.0     30.00480.0480.0     31.00460.0460.0     32.00",
    "CT   13   1   ANGRA 2    2   1350.1350.     20.001350.1350.     21.001350.1350.     22.00",
)

#: After ``HV 117``: ``HV 118`` floors plant 18's (A. VERMELHA) stage outflow
#: volume plus half its stored volume, ``HV 119`` caps pumping station 1's
#: stage pumped volume (fixed-width columns per the DECOMP manual).
_RHV_VOLUME_ANCHOR = "CV  117   1    43  -1.5866762     VARM"
_RHV_VOLUME_LINES = (
    "HV  118   1    4",
    "LV  118   1         10.0",
    "CV  118   1    18         1.0     VDEF",
    "CV  118   1    18         0.5     VARM",
    "HV  119   1    4",
    "LV  119   1                  500.0",
    "CV  119   1     1         1.0     VBOM",
)

#: ``HE 109`` (stage 4, violation flag 1) with its penalty blanked, same width.
_BLANK_HE_109 = (
    "HE  109  2          20.0  4     2400.0 0   1",
    "HE  109  2          20.0  4            0   1",
)

#: Subsystem 3's last ``CD`` curve at 10000 on every block, so the largest is not
#: the first bus.
_RAISED_CD_3 = (
    "CD   2    3   2PDEF      1     100   8291.25  100   8291.25  100   8291.25",
    "CD   2    3   2PDEF      1     100   10000.0  100   10000.0  100   10000.0",
)

#: DECOMP plant codes: BELO MONTE carries a converted ``tailrace_flow``; P. ESTRELA is an
#: FPHA plant without one.
_BELO_MONTE, _PORTO_ESTRELA = 288, 135
#: DECOMP plant codes with a dated ``AC COTVOL``, as BELO MONTE.
_JIRAU, _SANTO_ANTONIO, _PIMENTAL = 285, 287, 314
#: DECOMP plant code of CACU, held like P. ESTRELA by an undated ``AC COTVOL`` and
#: ``VOLMIN = VOLMAX``.
_CACU = 311

#: A mini-deck ``PQ`` line, and a series of 0.91 MW in every patamar, whose stage
#: mean over its maximum rounds above 1 at the last stage.
_PQ_ANCHOR = "PQ  SECO_UFVgd 1    4   810.75909.3310."
_FLAT_PQ_LINE = "PQ  PLANA      1    1    0.91 0.91 0.91"


def _deck_with_lines(
    deck: Path, tmp_path: Path, anchor: str, lines: tuple[str, ...]
) -> Path:
    """A copy of *deck* with *lines* inserted after the dadger line *anchor*."""
    copy = tmp_path / "deck"
    shutil.copytree(deck, copy)
    dadger = copy / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    assert text.count(f"{anchor}\n") == 1
    dadger.write_text(
        text.replace(
            f"{anchor}\n", f"{anchor}\n" + "".join(f"{line}\n" for line in lines)
        ),
        encoding="latin-1",
    )
    return copy


def _differing_cvu_deck(deck: Path, tmp_path: Path) -> Path:
    copy = _deck_with_lines(deck, tmp_path, _DIFFERING_CVU_ANCHOR, _DIFFERING_CVU_LINES)
    ct = Dadger.read(str(copy / "dadger.rv2")).ct(df=True)
    stage_2 = ct[ct["estagio"] == 2].set_index("codigo_usina")
    expected = {
        1: ([30.0, 31.0, 32.0], [500.0, 480.0, 460.0]),
        13: ([20.0, 21.0, 22.0], [1350.0, 1350.0, 1350.0]),
    }
    for code, (cvu, bounds) in expected.items():
        row = stage_2.loc[code]
        assert [row[f"cvu_{b}"] for b in (1, 2, 3)] == cvu
        assert [row[f"disponibilidade_{b}"] for b in (1, 2, 3)] == bounds
        assert [row[f"inflexibilidade_{b}"] for b in (1, 2, 3)] == bounds
    return copy


@requires_novomodelo_python
def test_decomp_mini_deck_converts_and_validates(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


@requires_novomodelo_python
def test_uh_spillage_ceiling_reaches_hydros_and_validates(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    hydros = {h["name"]: h for h in _hydros(dst)}
    guarapiranga, lajes = hydros["GUARAPIRANGA"], hydros["LAJES"]
    assert guarapiranga["spillage"] == {
        "min_spillage_m3s": None,
        "max_spillage_m3s": 500.0,
    }

    rows = pq.read_table(dst / "constraints" / "hydro_bounds.parquet").to_pylist()
    assert [
        r
        for r in rows
        if r["hydro_id"] == guarapiranga["id"] and r["max_spillage_m3s"] is not None
    ] == []

    lajes_rows = [r for r in rows if r["hydro_id"] == lajes["id"]]
    first_stage_blocks = [
        r for r in lajes_rows if r["stage_id"] == 0 and r["block_id"] is not None
    ]
    assert first_stage_blocks
    assert {r["max_spillage_m3s"] for r in first_stage_blocks} == {300.0}
    assert {r["stage_id"] for r in lajes_rows if r["max_spillage_m3s"] is not None} == {
        0
    }

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


@requires_novomodelo_python
def test_differing_ct_cvus_case_validates(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = _differing_cvu_deck(decomp_mini_deck, tmp_path)
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


@requires_novomodelo_python
def test_fe_contract_term_reaches_the_re_generic_constraint(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = _deck_with_lines(
        decomp_mini_deck, tmp_path, "FU   21   1    21         1.0", _CONTRACT_LINES
    )
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []
    document = json.loads(
        (dst / "constraints" / "generic_constraints.json").read_text(encoding="utf-8")
    )
    (re_21,) = [c for c in document["constraints"] if c["name"] == "RE_21"]
    assert re_21["expression"].endswith("- 0.5 * contract_import(0)")


@requires_novomodelo_python
def test_rhv_volume_tipo_case_validates(decomp_mini_deck: Path, tmp_path: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = _deck_with_lines(
        decomp_mini_deck, tmp_path, _RHV_VOLUME_ANCHOR, _RHV_VOLUME_LINES
    )
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


def _run_two_iterations(dst: Path, out: Path) -> None:
    """Train the converted case *dst* for two iterations, writing the run to *out*."""
    import novomodelo.run  # tier-2: guarded import inside the body, never module scope

    config_path = dst / "config.json"
    config = json.loads(config_path.read_text())
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
    config_path.write_text(json.dumps(config))
    novomodelo.run.run(str(dst), output_dir=str(out))


@requires_novomodelo_python
def test_decomp_mini_tailrace_flow_runs_and_reaches_the_tailrace(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    assert novomodelo.io.validate(str(dst))["valid"] is True

    out = tmp_path / "out"
    _run_two_iterations(dst, out)

    parquets = sorted((out / "simulation" / "hydros").rglob("*.parquet"))
    rows = pa.concat_tables(
        [
            pq.ParquetFile(path).read(
                columns=["hydro_id", "block_id", "tailrace_flow_m3s"]
            )
            for path in parquets
        ]
    ).to_pylist()

    def flows(code: int) -> list[float | None]:
        hydro_id = decomp_mini_case.id_map.hydro_id(code)
        return [
            r["tailrace_flow_m3s"]
            for r in rows
            if r["hydro_id"] == hydro_id and r["block_id"] is not None
        ]

    belo_monte, porto_estrela = flows(_BELO_MONTE), flows(_PORTO_ESTRELA)
    assert belo_monte
    assert None not in belo_monte
    assert max(f for f in belo_monte if f is not None) > 0
    assert porto_estrela
    assert None not in porto_estrela


def test_rhv_volume_tipos_write_stage_level_generic_rows(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _deck_with_lines(
        decomp_mini_deck, tmp_path, _RHV_VOLUME_ANCHOR, _RHV_VOLUME_LINES
    )
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True)

    vermelha = _hydro_named(_hydros(dst), "A. VERMELHA")
    document = json.loads(
        (dst / "constraints" / "generic_constraints.json").read_text(encoding="utf-8")
    )
    by_name = {c["name"]: c for c in document["constraints"]}
    hv_118, hv_119 = by_name["HV_118"], by_name["HV_119"]
    hydro_id = vermelha["id"]
    assert hv_118["expression"] == (
        f"hydro_outflow_volume({hydro_id}) + 0.5 * hydro_storage({hydro_id})"
    )
    assert hv_119["expression"] == "pumping_volume(1)"

    rows = pq.read_table(
        dst / "constraints" / "generic_constraint_bounds.parquet"
    ).to_pylist()
    floor = 10.0 + 0.5 * vermelha["reservoir"]["min_storage_hm3"]
    expected = {
        hv_118["id"]: (floor, None),
        hv_119["id"]: (None, 500.0),
    }
    for constraint_id, sides in expected.items():
        own = [r for r in rows if r["constraint_id"] == constraint_id]
        assert [r["stage_id"] for r in own] == [0, 1, 2, 3]
        assert all(r["block_id"] is None for r in own)
        assert {(r["bound_lower"], r["bound_upper"]) for r in own} == {sides}


def test_itaipu_50hz_generation_is_held_at_or_above_the_ande_load(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    itaipu = _hydro_named(_hydros(dst), "ITAIPU")
    group_50hz_bus = itaipu["unit_groups"][0]["bus_id"]
    document = json.loads(
        (dst / "constraints" / "generic_constraints.json").read_text(encoding="utf-8")
    )
    (ande,) = [c for c in document["constraints"] if c["name"] == "RI_ANDE"]
    assert ande["expression"] == (
        f"hydro_generation({itaipu['id']}, bus={group_50hz_bus})"
    )
    assert ande["id"] == max(c["id"] for c in document["constraints"])

    rows = [
        row
        for row in pq.read_table(
            dst / "constraints" / "generic_constraint_bounds.parquet"
        ).to_pylist()
        if row["constraint_id"] == ande["id"]
    ]
    # The deck's RI carga_ande: estágio 1 forward-filled to stage 2, estágio 4 on stage 3.
    weekly, monthly = [3954.0, 3760.0, 3178.5], [3505.0, 3332.0, 2817.5]
    assert [(r["stage_id"], r["block_id"], r["bound_lower"]) for r in rows] == [
        (stage_id, block_id, load)
        for stage_id, loads in enumerate([weekly, weekly, weekly, monthly])
        for block_id, load in enumerate(loads)
    ]
    assert all(r["bound_upper"] is None for r in rows)


def test_external_ncs_repeats_a_mean_that_rounds_above_one(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _deck_with_lines(decomp_mini_deck, tmp_path, _PQ_ANCHOR, (_FLAT_PQ_LINE,))
    dst = tmp_path / "converted"

    convert_decomp_case(deck, dst, force=True)

    scenarios = dst / "scenarios"
    stats = pq.read_table(scenarios / "non_controllable_stats.parquet").to_pandas()
    external = pq.read_table(scenarios / "external_ncs_scenarios.parquet").to_pandas()
    assert (stats["mean"] > 1.0).any()
    rows = external.merge(stats, on=["stage_id", "ncs_id"])
    assert len(rows) == len(external)
    assert rows["availability_factor"].tolist() == rows["mean"].tolist()


@pytest.mark.parametrize(
    ("kwargs", "digits"), [({"float_digits": 4}, 4), ({}, 15)], ids=["4", "default"]
)
def test_decomp_mini_deck_writes_json_floats_at_requested_digits(
    decomp_mini_deck: Path, tmp_path: Path, kwargs: FloatDigitsKwargs, digits: int
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, **kwargs)

    floats = case_json_floats(dst)
    assert floats
    assert all(value == float(f"{value:.{digits}g}") for value in floats)


@pytest.mark.parametrize(
    ("kwargs", "digits"),
    [({"float_digits": 17}, 17), ({}, DEFAULT_FLOAT_DIGITS)],
    ids=["17", "default"],
)
def test_decomp_mini_deck_reads_back_each_ac_level_monthly_volume_unchanged(
    decomp_mini_deck: Path,
    decomp_mini_case: DecompCase,
    tmp_path: Path,
    kwargs: FloatDigitsKwargs,
    digits: int,
) -> None:
    """``hydros.json`` holds, read back from disk, the very float
    ``monthly_reference_volumes`` gives at the writer's precision, which a
    parquet row written from that volume holds too."""
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, **kwargs)
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    hydros = {hydro["id"]: hydro for hydro in _hydros(dst)}

    checked: list[int] = []
    for code in sorted(effective.stage_level_codes):
        evaporation = hydros[decomp_mini_case.id_map.hydro_id(code)].get("evaporation")
        if evaporation is None:
            continue
        monthly = cast(
            "dict[int, float]",
            round_floats(
                monthly_reference_volumes(
                    plant_stage_volumes(effective, code), decomp_mini_case.calendar
                ),
                digits,
            ),
        )
        written = evaporation["reference_volumes_hm3"]
        assert {month: written[month - 1] for month in monthly} == monthly
        checked.append(code)
    assert checked


@pytest.mark.parametrize(
    "kwargs",
    [{"float_digits": 17}, {}, {"float_digits": 9}],
    ids=["17", "default", "9"],
)
def test_decomp_mini_deck_reads_each_ac_level_monthly_volume_on_an_area_plateau(
    decomp_mini_deck: Path,
    decomp_mini_case: DecompCase,
    tmp_path: Path,
    kwargs: FloatDigitsKwargs,
) -> None:
    """Read back from disk, the ``hydros.json`` evaporation reference volume of
    each plant whose ``AC`` sets its level, for each month a stage starts in,
    begins a run of ``hydro_geometry.parquet`` rows ``AREA_PLATEAU_HM3`` long at
    one area, where novomodelo reads a zero area slope and the plant's area."""
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, **kwargs)
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    hydros = {hydro["id"]: hydro for hydro in _hydros(dst)}
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    months = {stage.start_date.month for stage in decomp_mini_case.calendar}

    checked: list[int] = []
    for code in sorted(effective.stage_level_codes):
        hydro_id = decomp_mini_case.id_map.hydro_id(code)
        evaporation = hydros[hydro_id].get("evaporation")
        if evaporation is None:
            continue
        rows = geometry[geometry["hydro_id"] == hydro_id]
        volumes = rows["volume_hm3"].tolist()
        areas = rows["area_km2"].tolist()
        base = effective.base.loc[code]
        vc = [float(base[f"a{i}_volume_cota"]) for i in range(5)]
        ca = [float(base[f"a{i}_cota_area"]) for i in range(5)]
        for month in months:
            reference = evaporation["reference_volumes_hm3"][month - 1]
            start = volumes.index(reference)
            end = volumes.index(reference + AREA_PLATEAU_HM3)
            assert len(set(areas[start : end + 1])) == 1
            assert _mirrored_area_slope(volumes, areas, reference) == 0.0
            assert _mirrored_area(volumes, areas, reference) == pytest.approx(
                evaluate_cota(ca, evaluate_cota(vc, reference)), abs=0.1
            )
        checked.append(code)
    assert checked


def test_decomp_mini_deck_geometry_rises_through_each_ac_level_stage_point(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    """Read back from disk, the ``hydro_geometry.parquet`` rows of each plant
    whose ``AC`` sets its level rise in volume, never fall in height or
    area, and hold each stage's volume and cota as one exact row."""
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()

    checked: list[int] = []
    for code in sorted(effective.stage_level_codes):
        rows = geometry[geometry["hydro_id"] == decomp_mini_case.id_map.hydro_id(code)]
        volumes = rows["volume_hm3"].tolist()
        heights = rows["height_m"].tolist()
        areas = rows["area_km2"].tolist()
        assert order_breaks(volumes, heights) == [], code
        assert all(a <= b for a, b in zip(areas, areas[1:], strict=False)), code
        written = set(zip(volumes, heights, strict=True))
        for stage in plant_stage_volumes(effective, code):
            assert stage is not None, code
            assert (stage.volume_hm3, stage.forebay_cota_m) in written, code
        checked.append(code)
    assert checked == [
        _PORTO_ESTRELA,
        _JIRAU,
        _SANTO_ANTONIO,
        _BELO_MONTE,
        _CACU,
        _PIMENTAL,
    ]


def _evaporation_models_by_stage(out: Path) -> dict[int, dict[int, dict]]:
    """novomodelo's resolved evaporation model rows in the run output *out*,
    by hydro id and then study stage id."""
    by_hydro: dict[int, dict[int, dict]] = {}
    for row in pq.read_table(
        out / "hydro_models" / "evaporation_models.parquet"
    ).to_pylist():
        by_hydro.setdefault(row["hydro_id"], {})[row["stage_id"]] = row
    return by_hydro


@requires_novomodelo_python
@pytest.mark.parametrize("kwargs", [{}, {"float_digits": 17}], ids=["default", "17"])
@pytest.mark.parametrize("edited", [False, True], ids=["mini", "jirau_below_range"])
def test_ac_level_evaporation_reads_the_monthly_plateau(
    tmp_path: Path, kwargs: FloatDigitsKwargs, edited: bool
) -> None:
    """On the mini deck and on ``write_stage_level_findings_copy``,
    novomodelo resolves every study stage of the evaporation of a plant
    whose ``AC`` sets its level at the ``hydros.json`` reference volume of the stage's start
    month, with a zero volume slope and an intercept of ``k`` times the
    ``hydro_geometry.parquet`` area there."""
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = (
        write_stage_level_findings_copy(tmp_path / "deck")
        if edited
        else DECOMP_MINI_DECK
    )
    case = DecompCase.from_directory(deck)
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True, **kwargs)
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True, result["errors"]
    assert result["errors"] == []
    out = tmp_path / "out"
    _run_two_iterations(dst, out)

    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    hydros = {hydro["id"]: hydro for hydro in _hydros(dst)}
    stages = json.loads((dst / "stages.json").read_text(encoding="utf-8"))["stages"]
    stage_starts = {
        stage["id"]: date.fromisoformat(stage["start_date"]) for stage in stages
    }
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    models = _evaporation_models_by_stage(out)

    checked: list[int] = []
    for code in sorted(effective.stage_level_codes):
        hydro_id = case.id_map.hydro_id(code)
        evaporation = hydros[hydro_id].get("evaporation")
        if evaporation is None:
            continue
        rows = geometry[geometry["hydro_id"] == hydro_id]
        volumes, areas = rows["volume_hm3"].tolist(), rows["area_km2"].tolist()
        assert models[hydro_id].keys() == stage_starts.keys(), f"plant {code}"
        for stage_id, start in stage_starts.items():
            model = models[hydro_id][stage_id]
            reference = evaporation["reference_volumes_hm3"][start.month - 1]
            # mm over km² per month -> m³/s: the calendar month's hours, not the
            # stage's (novomodelo's evaporation.rs::hours_in_calendar_month).
            k = evaporation["coefficients_mm"][start.month - 1] / (
                3.6 * 24 * monthrange(start.year, start.month)[1]
            )
            where = f"plant {code}, stage {stage_id}"
            assert model["volume_slope_m3s_per_hm3"] == pytest.approx(0.0, abs=1e-12), (
                where
            )
            assert model["reference_volume_hm3"] == reference, where
            assert _mirrored_area_slope(volumes, areas, reference) == 0.0, where
            assert model["intercept_m3s"] == pytest.approx(
                k * _mirrored_area(volumes, areas, reference), rel=1e-6
            ), where
        checked.append(code)
    assert checked == [_PORTO_ESTRELA, _JIRAU, _SANTO_ANTONIO, _BELO_MONTE, _CACU]


def _stage_models_by_code(dst: Path, case: DecompCase) -> dict[int, list[dict]]:
    """Each plant's model entry per stage, by plant code, read back from
    *dst*'s ``hydro_production_models.json``."""
    codes = {case.id_map.hydro_id(code): code for code in case.id_map.hydro_codes}
    n_stages = len(case.calendar)
    by_code: dict[int, list[dict]] = {}
    for model in json.loads(
        (dst / "system" / "hydro_production_models.json").read_text(encoding="utf-8")
    )["production_models"]:
        entries: list[dict] = []
        for stage_range in model["stage_ranges"]:
            end = stage_range.pop("end_stage_id")
            start = stage_range.pop("start_stage_id")
            last = n_stages - 1 if end is None else end
            entries.extend([stage_range] * (last - start + 1))
        assert len(entries) == n_stages
        by_code[codes[model["hydro_id"]]] = entries
    return by_code


def test_decomp_mini_deck_fits_each_ac_level_plant_at_its_stage_volume(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    """Read back from disk, every stage of a plant whose ``AC`` sets its level
    is fit over a one-point window at its ``plant_stage_volumes`` volume and
    references that volume: JIRAU off its initial volume, BELO MONTE and
    PIMENTAL at their ``AC VOLMIN = VOLMAX`` level, which changes on stage 2."""
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    models = _stage_models_by_code(dst, decomp_mini_case)

    assert effective.stage_level_codes == {
        _PORTO_ESTRELA,
        _JIRAU,
        _SANTO_ANTONIO,
        _BELO_MONTE,
        _CACU,
        _PIMENTAL,
    }
    for code in sorted(effective.stage_level_codes):
        for entry, volume in zip(
            models[code], plant_stage_volumes(effective, code), strict=True
        ):
            assert volume is not None
            assert entry["model"] == "fpha"
            assert entry["fpha_config"]["fitting_window"] == {
                "volume_min_hm3": pytest.approx(volume.volume_hm3, abs=1e-9),
                "volume_max_hm3": pytest.approx(volume.volume_hm3, abs=1e-9),
            }
            assert entry["reference_volume"] == {
                "volume_hm3": pytest.approx(volume.volume_hm3, abs=1e-9)
            }
    initial = converted_initial_volumes(decomp_mini_case, effective=effective)
    assert models[_JIRAU][0]["reference_volume"]["volume_hm3"] != pytest.approx(
        initial[_JIRAU], abs=0.1
    )
    for code in (_BELO_MONTE, _PIMENTAL):
        assert [
            entry["fpha_config"]["fitting_window"]["volume_min_hm3"]
            for entry in models[code]
        ] == [2244.02, 2244.02, 2236.88, 2236.88]


@pytest.mark.parametrize(
    ("code", "level_hm3", "cotvol_m"),
    [(_PORTO_ESTRELA, 95.37, 256.72), (_CACU, 214.08, 476.18)],
    ids=["porto_estrela", "cacu"],
)
def test_decomp_mini_deck_holds_each_reservoir_at_its_ac_level(
    decomp_mini_deck: Path,
    decomp_mini_case: DecompCase,
    tmp_path: Path,
    code: int,
    level_hm3: float,
    cotvol_m: float,
) -> None:
    """Read back from disk, a reservoir whose undated ``AC`` holds it at one
    level, past its ``hidr.dat`` maximum volume for P. ESTRELA, declares that
    level as its whole storage range, takes no storage row, references the
    level in every production model, and reads its ``COTVOL`` cota there off
    ``hydro_geometry.parquet``."""
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    hydro_id = decomp_mini_case.id_map.hydro_id(code)

    hydro = {h["id"]: h for h in _hydros(dst)}[hydro_id]
    assert hydro["reservoir"]["min_storage_hm3"] == level_hm3
    assert hydro["reservoir"]["max_storage_hm3"] == level_hm3
    bounds = pq.read_table(dst / "constraints" / "hydro_bounds.parquet").to_pandas()
    rows = bounds[bounds["hydro_id"] == hydro_id]
    assert rows[["min_storage_hm3", "max_storage_hm3"]].isna().all(axis=None)
    (model,) = [
        model
        for model in json.loads(
            (dst / "system" / "hydro_production_models.json").read_text(
                encoding="utf-8"
            )
        )["production_models"]
        if model["hydro_id"] == hydro_id
    ]
    assert [entry["reference_volume"] for entry in model["stage_ranges"]] == [
        {"volume_hm3": level_hm3}
    ] * len(model["stage_ranges"])
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    curve = geometry[geometry["hydro_id"] == hydro_id]
    assert np.interp(level_hm3, curve["volume_hm3"], curve["height_m"]) == (
        pytest.approx(cotvol_m, abs=COTA_TOLERANCE_M)
    )


_DATED_COTVOL_FPHA_REPORTS = (
    Path(__file__).resolve().parents[1] / "fixtures" / "decomp_results_dated_cotvol"
)
_AC_LEVELS_BELOW_RANGE_FPHA_REPORTS = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "decomp_results_ac_levels_below_range"
)
_FPHA_TURBINED_POINTS = 5
#: Largest gap between the two models' FPHA envelopes, as a fraction of
#: DECOMP's generation at the grid's largest turbined flow.
_FPHA_GENERATION_TOLERANCE = 0.01
#: The stage and ``COTVOL`` level (m), below JIRAU's ``hidr.dat`` minimum
#: volume, that ``write_stage_level_findings_copy`` gives JIRAU.
_JIRAU_EXTENDED_STAGE, _JIRAU_EXTENDED_COTVOL_M = 3, 82.5

_Plane = tuple[float, float, float]


def _envelope_mw(planes: Iterable[_Plane], v: float, q: float) -> float:
    """The lowest of *planes*, each ``(MW, MW/hm³, MW/(m³/s))``, at storage *v*
    (hm³) and turbined flow *q* (m³/s), with no spillage or lateral flow."""
    return min(intercept + dv * v + dq * q for intercept, dv, dq in planes)


def _fpha_planes(
    out: Path, reports: Path
) -> tuple[
    dict[tuple[int, int], list[_Plane]],
    dict[tuple[int, int], list[_Plane]],
    dict[tuple[int, int], dict],
]:
    """The planes novomodelo fit in the run *out*, by ``(hydro_id, stage_id)``,
    and DECOMP's planes and ``eco_fpha_`` grid rows in *reports*, by ``(plant
    code, period)``, periods counting from 1; DECOMP's planes are scaled by
    their correction factor.

    novomodelo's ``gamma_v`` multiplies absolute storage; DECOMP's volume
    coefficient, the storage above the ``hidr.dat`` minimum."""
    fitted = read_novomodelo_fpha_planes(out)
    assert fitted is not None
    converted: dict[tuple[int, int], list[_Plane]] = {}
    for row in fitted.iter_rows(named=True):
        converted.setdefault((row["hydro_id"], row["stage_id"]), []).append(
            (row["kappa"] * row["gamma_0"], row["gamma_v"], row["gamma_q"])
        )
    source: dict[tuple[int, int], list[_Plane]] = {}
    for row in read_avl_cortesfpha(reports).iter_rows(named=True):
        factor = row["fator_correcao"]
        source.setdefault((row["codigo_usina"], row["estagio"]), []).append(
            (
                factor * row["rhs"],
                factor * row["coeficiente_volume_util"],
                factor * row["coeficiente_vazao_turbinada"],
            )
        )
    grids = {
        (row["codigo_usina"], row["estagio"]): row
        for row in read_eco_fpha(reports).iter_rows(named=True)
    }
    return converted, source, grids


@requires_novomodelo_python
def test_dated_cotvol_fpha_matches_decomp_planes(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    """On every stage of every dated ``AC COTVOL`` plant, the planes
    novomodelo fits give the generation of DECOMP's planes on the
    ``eco_fpha_`` turbined-flow grid within 1%, and ``hydro_geometry.parquet``
    reads the stage's forebay cota at its fitting volume."""
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []
    out = tmp_path / "out"
    _run_two_iterations(dst, out)

    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )
    models = _stage_models_by_code(dst, decomp_mini_case)
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    converted, source, grids = _fpha_planes(out, _DATED_COTVOL_FPHA_REPORTS)

    checked: list[tuple[int, int]] = []
    for code in (_JIRAU, _SANTO_ANTONIO, _BELO_MONTE, _PIMENTAL):
        hydro_id = decomp_mini_case.id_map.hydro_id(code)
        hidr_minimum = float(decomp_mini_case.hidr.loc[code, "volume_minimo"])
        rows = geometry[geometry["hydro_id"] == hydro_id]
        for stage_id, volume in enumerate(plant_stage_volumes(effective, code)):
            where = f"plant {code}, stage {stage_id}"
            assert volume is not None, where
            period = stage_id + 1
            grid = grids[code, period]
            storage = grid["volume_armazenado_minimo"]
            q_max = grid["vazao_turbinada_maxima"]
            useful = storage - hidr_minimum
            tolerance = _FPHA_GENERATION_TOLERANCE * _envelope_mw(
                source[code, period], useful, q_max
            )
            for q in np.linspace(0.0, q_max, _FPHA_TURBINED_POINTS):
                assert _envelope_mw(
                    converted[hydro_id, stage_id], storage, q
                ) == pytest.approx(
                    _envelope_mw(source[code, period], useful, q), abs=tolerance
                ), f"{where}, {q:.1f} m³/s"
            window = models[code][stage_id]["fpha_config"]["fitting_window"]
            fitting_volume = window["volume_min_hm3"]
            assert window["volume_max_hm3"] == fitting_volume, where
            height = np.interp(fitting_volume, rows["volume_hm3"], rows["height_m"])
            assert height == pytest.approx(
                volume.forebay_cota_m, abs=COTA_TOLERANCE_M
            ), where
            checked.append((code, stage_id))
    assert checked == [
        (code, stage_id)
        for code in (_JIRAU, _SANTO_ANTONIO, _BELO_MONTE, _PIMENTAL)
        for stage_id in range(4)
    ]


@requires_novomodelo_python
def test_ac_levels_below_the_range_match_the_october_decomp_planes(
    tmp_path: Path,
) -> None:
    """With the October 2026 ``AC`` levels below the ``hidr.dat`` minimum
    volume, JIRAU (``COTVOL`` only) and BELO MONTE (``COTVOL`` and ``VOLMIN =
    VOLMAX``) are fit on every stage over a one-point window below that
    minimum, and the planes novomodelo fits there give the generation of
    DECOMP's October planes within 1% up to the smaller of the ``eco_fpha_``
    and the converted fit's largest turbined flow."""
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = write_october_ac_levels_copy(tmp_path / "deck")
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True, boundary_fcf=False)
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []
    out = tmp_path / "out"
    _run_two_iterations(dst, out)

    case = DecompCase.from_directory(deck)
    models = _stage_models_by_code(dst, case)
    converted, source, grids = _fpha_planes(out, _AC_LEVELS_BELOW_RANGE_FPHA_REPORTS)

    checked: list[tuple[int, int]] = []
    for code, fitting_volume in (
        (_JIRAU, pytest.approx(1239.916, abs=1e-3)),
        (_BELO_MONTE, pytest.approx(1715.01, abs=1e-9)),
    ):
        hydro_id = case.id_map.hydro_id(code)
        hidr_minimum = float(case.hidr.loc[code, "volume_minimo"])
        for stage_id in range(4):
            where = f"plant {code}, stage {stage_id}"
            fpha_config = models[code][stage_id]["fpha_config"]
            window = fpha_config["fitting_window"]
            assert window["volume_min_hm3"] == window["volume_max_hm3"], where
            assert window["volume_min_hm3"] == fitting_volume, where
            assert window["volume_min_hm3"] < hidr_minimum, where
            period = stage_id + 1
            grid = grids[code, period]
            storage = grid["volume_armazenado_minimo"]
            useful = storage - hidr_minimum
            q_top = min(
                grid["vazao_turbinada_maxima"], fpha_config["turbined_fit_max_m3s"]
            )
            tolerance = _FPHA_GENERATION_TOLERANCE * _envelope_mw(
                source[code, period], useful, q_top
            )
            for q in np.linspace(0.0, q_top, _FPHA_TURBINED_POINTS):
                assert _envelope_mw(
                    converted[hydro_id, stage_id], storage, q
                ) == pytest.approx(
                    _envelope_mw(source[code, period], useful, q), abs=tolerance
                ), f"{where}, {q:.1f} m³/s"
            checked.append((code, stage_id))
    assert checked == [
        (code, stage_id) for code in (_JIRAU, _BELO_MONTE) for stage_id in range(4)
    ]


def test_dated_cotvol_stage_below_the_range_reads_its_level_past_the_minimum(
    tmp_path: Path,
) -> None:
    """On the stage whose ``COTVOL`` level lies below JIRAU's ``hidr.dat``
    minimum volume, the stage is fit below that volume, on the prolonged
    polynomial, and ``hydro_geometry.parquet`` reads the level there."""
    deck = write_stage_level_findings_copy(tmp_path / "deck")
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True, boundary_fcf=False)
    case = DecompCase.from_directory(deck)
    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)

    stage = plant_stage_volumes(effective, _JIRAU)[_JIRAU_EXTENDED_STAGE]
    assert stage is not None
    assert stage.extended_side == "below"
    assert stage.cotvol_cota_m == pytest.approx(_JIRAU_EXTENDED_COTVOL_M)
    window = _stage_models_by_code(dst, case)[_JIRAU][_JIRAU_EXTENDED_STAGE][
        "fpha_config"
    ]["fitting_window"]
    assert window["volume_min_hm3"] == window["volume_max_hm3"]
    assert window["volume_min_hm3"] < float(case.hidr.loc[_JIRAU, "volume_minimo"])
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    rows = geometry[geometry["hydro_id"] == case.id_map.hydro_id(_JIRAU)]
    height = np.interp(window["volume_min_hm3"], rows["volume_hm3"], rows["height_m"])
    assert height == pytest.approx(_JIRAU_EXTENDED_COTVOL_M, abs=COTA_TOLERANCE_M)


@requires_novomodelo_python
def test_a_runofriver_plant_extended_below_its_range_validates_and_fits(
    tmp_path: Path,
) -> None:
    """With JIRAU's stage-3 ``COTVOL`` level below its ``hidr.dat`` minimum
    volume, ``hydros.json`` declares JIRAU's range down to that stage's
    volume while ``hydro_bounds.parquet`` locks every stage at the
    ``hidr.dat`` reference volume; novomodelo validates the case and fits
    stage 3 where ``hydro_geometry.parquet`` reads the level."""
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = write_stage_level_findings_copy(tmp_path / "deck")
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True)
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True, result["errors"]
    assert result["errors"] == []
    out = tmp_path / "out"
    _run_two_iterations(dst, out)

    case = DecompCase.from_directory(deck)
    hydro_id = case.id_map.hydro_id(_JIRAU)
    hidr = case.hidr.loc[_JIRAU]
    window = _stage_models_by_code(dst, case)[_JIRAU][_JIRAU_EXTENDED_STAGE][
        "fpha_config"
    ]["fitting_window"]
    assert window["volume_min_hm3"] == window["volume_max_hm3"]
    reservoir = {h["id"]: h for h in _hydros(dst)}[hydro_id]["reservoir"]
    assert reservoir["min_storage_hm3"] == window["volume_min_hm3"]
    assert reservoir["min_storage_hm3"] < float(hidr["volume_minimo"])
    bounds = pq.read_table(dst / "constraints" / "hydro_bounds.parquet").to_pandas()
    rows = bounds[bounds["hydro_id"] == hydro_id]
    assert rows["stage_id"].tolist() == list(range(len(case.calendar)))
    reference = float(hidr["volume_referencia"])
    assert rows["min_storage_hm3"].tolist() == [reference] * len(case.calendar)
    assert rows["max_storage_hm3"].tolist() == [reference] * len(case.calendar)
    fitted = read_novomodelo_fpha_planes(out)
    assert fitted is not None
    assert (hydro_id, _JIRAU_EXTENDED_STAGE) in {
        (row["hydro_id"], row["stage_id"]) for row in fitted.iter_rows(named=True)
    }
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    curve = geometry[geometry["hydro_id"] == hydro_id]
    height = np.interp(window["volume_min_hm3"], curve["volume_hm3"], curve["height_m"])
    assert height == pytest.approx(_JIRAU_EXTENDED_COTVOL_M, abs=COTA_TOLERANCE_M)


@requires_novomodelo_python
def test_a_reservoir_held_above_its_range_validates_and_fits(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    """P. ESTRELA, held by its ``AC`` at 95.37 hm³, above its ``hidr.dat``
    maximum volume, declares that level as its whole storage range,
    references it in every production model, and reads its 256.72 m
    ``COTVOL`` there off a ``hydro_geometry.parquet`` curve that rises from the
    ``hidr.dat`` minimum volume past the maximum; novomodelo validates the
    case and trains on it."""
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True, result["errors"]
    assert result["errors"] == []
    _run_two_iterations(dst, tmp_path / "out")

    hydro_id = decomp_mini_case.id_map.hydro_id(_PORTO_ESTRELA)
    hidr = decomp_mini_case.hidr.loc[_PORTO_ESTRELA]
    reservoir = {h["id"]: h for h in _hydros(dst)}[hydro_id]["reservoir"]
    assert reservoir == {"min_storage_hm3": 95.37, "max_storage_hm3": 95.37}
    assert [
        entry["reference_volume"]
        for entry in _stage_models_by_code(dst, decomp_mini_case)[_PORTO_ESTRELA]
    ] == [{"volume_hm3": 95.37}] * len(decomp_mini_case.calendar)
    geometry = pq.read_table(dst / "system" / "hydro_geometry.parquet").to_pandas()
    curve = geometry[geometry["hydro_id"] == hydro_id]
    volumes, heights = curve["volume_hm3"].tolist(), curve["height_m"].tolist()
    assert order_breaks(volumes, heights) == []
    assert volumes[0] == float(hidr["volume_minimo"])
    assert volumes[-1] > 95.37 > float(hidr["volume_maximo"])
    assert np.interp(float(hidr["volume_maximo"]), volumes, heights) < (
        256.72 - COTA_TOLERANCE_M
    )
    assert np.interp(95.37, volumes, heights) == pytest.approx(
        256.72, abs=COTA_TOLERANCE_M
    )


#: ``MP 285`` (JIRAU) with a zero maintenance factor on stage 0, which zeroes the
#: stage's turbined-flow limit.
_JIRAU_STAGE_0_OUTAGE = (
    "MP  285  0.9800.9800.9801.000\n",
    "MP  285  0.0000.9800.9801.000\n",
)
#: ``AC PROESP`` zeroing SANTO ANTONIO's specific productivity, which takes it
#: off the FPHA set, after its first ``AC COTVOL`` record.
_SANTO_ANTONIO_COTVOL = (
    "AC  287  COTVOL        1          71.30                              MAR  1 2026"
)
_SANTO_ANTONIO_ZERO_PROESP = ("AC  287  PROESP       0.00000",)


@pytest.fixture(scope="module")
def dated_cotvol_without_fpha_stages(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, DecompCase]:
    """The mini deck with JIRAU out of service on stage 0 and SANTO ANTONIO
    off the FPHA set, converted, and the edited deck parsed."""
    root = tmp_path_factory.mktemp("dated_cotvol_without_fpha_stages")
    deck = _deck_with_lines(
        DECOMP_MINI_DECK, root, _SANTO_ANTONIO_COTVOL, _SANTO_ANTONIO_ZERO_PROESP
    )
    dadger = deck / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    available, outage = _JIRAU_STAGE_0_OUTAGE
    assert text.count(available) == 1
    dadger.write_text(text.replace(available, outage), encoding="latin-1")
    dst = root / "converted"
    convert_decomp_case(deck, dst, force=True)
    return dst, DecompCase.from_directory(deck)


def test_dated_cotvol_constant_productivity_stages_reference_the_stage_volume(
    dated_cotvol_without_fpha_stages: tuple[Path, DecompCase],
) -> None:
    """Read back from disk, JIRAU's stage-0 outage model and every stage of
    SANTO ANTONIO, off the FPHA set, reference the stage's ``COTVOL`` volume."""
    dst, case = dated_cotvol_without_fpha_stages
    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    models = _stage_models_by_code(dst, case)

    jirau = plant_stage_volumes(effective, _JIRAU)[0]
    assert jirau is not None
    assert models[_JIRAU][0] == {
        "model": "constant_productivity",
        "productivity_mw_per_m3s": 0.0,
        "reference_volume": {"volume_hm3": pytest.approx(jirau.volume_hm3, abs=1e-9)},
    }
    assert models[_JIRAU][1]["model"] == "fpha"
    assert _SANTO_ANTONIO in effective.stage_level_codes
    for entry, volume in zip(
        models[_SANTO_ANTONIO],
        plant_stage_volumes(effective, _SANTO_ANTONIO),
        strict=True,
    ):
        assert volume is not None
        assert entry == {
            "model": "constant_productivity",
            "reference_volume": {
                "volume_hm3": pytest.approx(volume.volume_hm3, abs=1e-9)
            },
        }


@requires_novomodelo_python
def test_dated_cotvol_constant_productivity_stages_validate(
    dated_cotvol_without_fpha_stages: tuple[Path, DecompCase],
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst, _ = dated_cotvol_without_fpha_stages
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


_BUS_DEFICIT_OVERRIDES = "constraints/penalty_overrides_bus_deficit.parquet"

_TWO_CURVES = (
    "CD   1    {s}   1PDEF      1       1   4145.63    1   4145.63    1   4145.63\n"
    "CD   2    {s}   2PDEF      1     100   8291.25  100   8291.25  100   8291.25\n"
)
_ONE_CURVE = (
    "CD   1    {s}   1PDEF      1     100   8291.25  100   8291.25  100   8291.25\n"
)


def _single_curve_deck(deck: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "deck"
    shutil.copytree(deck, copy)
    dadger = copy / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    for subsystem in (1, 2, 3, 4):
        two_curves = _TWO_CURVES.format(s=subsystem)
        assert text.count(two_curves) == 1
        text = text.replace(two_curves, _ONE_CURVE.format(s=subsystem))
    dadger.write_text(text, encoding="latin-1")
    return copy


def test_a_one_curve_decomp_deck_gates_but_writes_no_bus_deficit_override(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    with (
        patch.object(
            emission_checks,
            "check_bound_row_uniqueness",
            wraps=emission_checks.check_bound_row_uniqueness,
        ) as uniqueness,
        patch.object(
            emission_checks,
            "check_bus_deficit_curves",
            wraps=emission_checks.check_bus_deficit_curves,
        ) as curves,
    ):
        report = convert_decomp_case(
            _single_curve_deck(decomp_mini_deck, tmp_path), dst
        )

    written = {
        Path(path).relative_to(dst).as_posix() for path in report.would_write_paths
    }
    assert _BUS_DEFICIT_OVERRIDES not in written
    assert not (dst / _BUS_DEFICIT_OVERRIDES).exists()
    [call] = uniqueness.call_args_list
    [deficit] = [family for family in call.args[0] if family.label == "Bus deficit"]
    assert deficit.table is None
    curves.assert_called_once()
    assert curves.call_args.args[1] is None
    buses = json.loads((dst / "system" / "buses.json").read_text(encoding="utf-8"))[
        "buses"
    ]
    assert [bus.get("deficit_segments") for bus in buses] == [
        [{"depth_mw": None, "cost": 8291.25}]
    ] * 4 + [None, None]


def test_decomp_mini_deck_writes_a_deficit_depth_per_curve_bus_stage_block_and_segment(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst)
    buses = json.loads((dst / "system" / "buses.json").read_text(encoding="utf-8"))[
        "buses"
    ]
    stages = json.loads((dst / "stages.json").read_text(encoding="utf-8"))["stages"]
    rows = pq.read_table(dst / _BUS_DEFICIT_OVERRIDES).to_pylist()
    loads = (
        Dadger.read(str(decomp_mini_deck / "dadger.rv2"))
        .dp(df=True)
        .set_index(["estagio", "codigo_submercado"])
    )
    hours = {
        (stage["id"], block["id"]): block["hours"]
        for stage in stages
        for block in stage["blocks"]
    }

    assert len(rows) == 96
    assert {
        (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
        for row in rows
    } == {
        (bus_id, stage["id"], block["id"], segment)
        for bus_id in (1, 2, 3, 4)
        for stage in stages
        for block in stage["blocks"]
        for segment in (0, 1)
    }
    for row in rows:
        if row["segment_index"] == 1:
            assert row["depth_mw"] is None
            continue
        load = loads.loc[
            (row["stage_id"] + 1, row["bus_id"]), f"carga_{row['block_id'] + 1}"
        ]
        assert row["depth_mw"] == pytest.approx(0.01 * load, rel=1e-12)
    [first] = [
        row
        for row in rows
        if (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
        == (1, 0, 0, 0)
    ]
    assert first["depth_mw"] == pytest.approx(512.59, rel=1e-12)
    for bus in buses[:4]:
        segments = bus["deficit_segments"]
        depths = [
            (row["depth_mw"], hours[(row["stage_id"], row["block_id"])])
            for row in rows
            if row["bus_id"] == bus["id"] and row["segment_index"] == 0
        ]
        assert [segment["cost"] for segment in segments] == [4145.63, 8291.25]
        assert segments[0]["depth_mw"] == pytest.approx(
            sum(depth * h for depth, h in depths) / sum(h for _, h in depths),
            rel=1e-12,
        )


def test_decomp_mini_deck_writes_the_same_deficit_depths_on_every_run(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    convert_decomp_case(decomp_mini_deck, first)
    convert_decomp_case(decomp_mini_deck, second)
    table = pq.read_table(first / _BUS_DEFICIT_OVERRIDES)
    stages = json.loads((first / "stages.json").read_text(encoding="utf-8"))["stages"]
    keys = list(
        zip(
            *(
                table.column(name).to_pylist()
                for name in ("bus_id", "stage_id", "block_id", "segment_index")
            ),
            strict=True,
        )
    )

    assert table.equals(pq.read_table(second / _BUS_DEFICIT_OVERRIDES))
    assert keys == sorted(keys)
    assert set(table.column("stage_id").to_pylist()) == {
        stage["id"] for stage in stages
    }


@requires_novomodelo_python
@requires_bus_deficit_overrides
def test_decomp_mini_deck_validates_with_its_deficit_depth_file(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    assert (dst / _BUS_DEFICIT_OVERRIDES).is_file()
    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


def test_differing_ct_cvus_write_exact_block_cost_rows(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _differing_cvu_deck(decomp_mini_deck, tmp_path)
    base_dst = tmp_path / "base"
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, base_dst, force=True)
    convert_decomp_case(deck, dst, force=True)

    thermals = json.loads(
        (dst / "system" / "thermals.json").read_text(encoding="utf-8")
    )["thermals"]
    ids = {t["name"]: t["id"] for t in thermals}
    angra_1, angra_2 = ids["ANGRA 1"], ids["ANGRA 2"]

    keyed = []
    for case in (base_dst, dst):
        table = pq.read_table(case / "constraints" / "thermal_bounds.parquet")
        rows = table.to_pylist()
        by_key = {(r["thermal_id"], r["stage_id"], r["block_id"]): r for r in rows}
        assert len(by_key) == len(rows)
        keyed.append(by_key)
    base_rows, rows = keyed

    expected = {
        (angra_1, 1, 0): (500.0, 500.0, 30.0),
        (angra_1, 1, 1): (480.0, 480.0, 31.0),
        (angra_1, 1, 2): (460.0, 460.0, 32.0),
        (angra_1, 1, None): (None, None, pytest.approx(31.202380952380953)),
    }
    stage_means = {
        1: 21.202380952380953,
        2: 21.31547619047619,
        3: 21.26388888888889,
    }
    for stage_id, mean in stage_means.items():
        expected[angra_2, stage_id, None] = (1350.0, 1350.0, pytest.approx(mean))
        for block_id, cvu in enumerate((20.0, 21.0, 22.0)):
            expected[angra_2, stage_id, block_id] = (None, None, cvu)

    touched = {(angra_1, 1), *((angra_2, stage_id) for stage_id in stage_means)}
    assert {
        key: (r["min_generation_mw"], r["max_generation_mw"], r["cost_per_mwh"])
        for key, r in rows.items()
        if key[:2] in touched
    } == expected
    assert {k: r for k, r in rows.items() if k[:2] not in touched} == {
        k: r for k, r in base_rows.items() if k[:2] not in touched
    }

    assert (dst / "system" / "thermals.json").read_bytes() == (
        base_dst / "system" / "thermals.json"
    ).read_bytes()


def test_decomp_mini_micro_tier_keeps_its_order(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    penalties = json.loads((dst / "penalties.json").read_text(encoding="utf-8"))
    lines = json.loads((dst / "system" / "lines.json").read_text(encoding="utf-8"))[
        "lines"
    ]
    h = penalties["hydro"]
    assert h["turbined_cost"] > h["spillage_cost"] > 0
    assert h["diversion_cost"] == 0.0

    carrying = [line for line in lines if "exchange_cost" in line]
    (fictitious,) = {line["exchange_cost"] for line in carrying}
    assert penalties["line"]["exchange_cost"] > fictitious > 0
    assert all(
        line["exchange_cost"]
        == penalties["line"]["exchange_cost"] * FICTITIOUS_EXCHANGE_FACTOR
        for line in carrying
    )

    violation_floor = min(
        h[k]
        for k in (
            "turbined_violation_below_cost",
            "outflow_violation_below_cost",
            "outflow_violation_above_cost",
            "evaporation_violation_cost",
            "water_withdrawal_violation_cost",
        )
    )
    assert max(h["spillage_cost"], h["diversion_cost"]) < violation_floor


def test_decomp_mini_prices_rhe_at_its_own_penalty_and_other_hard_slacks_at_the_source_model_big_m(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    hydro = json.loads((dst / "penalties.json").read_text(encoding="utf-8"))["hydro"]
    constraints = json.loads(
        (dst / "constraints" / "generic_constraints.json").read_text(encoding="utf-8")
    )["constraints"]
    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))

    flow = 44579637.342465155
    expected_hydro = {
        "generation_violation_below_cost": 7047612.5,
        "turbined_violation_below_cost": flow,
        "outflow_violation_below_cost": flow,
        "outflow_violation_above_cost": flow,
        "evaporation_violation_cost": flow,
        "water_withdrawal_violation_cost": flow,
        "storage_violation_below_cost": 12383232595.12921,
        "inflow_nonnegativity_cost": 445796373.42465156,
        "fpha_violation_cost": 7126462.7875,
        "filling_target_violation_cost": 13111565.019916823,
    }
    for key, expected in expected_hydro.items():
        assert hydro[key] == pytest.approx(expected, rel=1e-12), key

    slacks: dict[str, list[dict[str, object]]] = {}
    for constraint in constraints:
        slack = constraint.get("slack", {})
        if slack.get("enabled"):
            name = constraint["name"]
            prefix = "RI_ANDE" if name.startswith("RI_ANDE") else name.split("_")[0]
            slacks.setdefault(prefix, []).append(slack)
    assert {prefix: len(group) for prefix, group in slacks.items()} == {
        "RE": 58,
        "HQ": 3,
        "HV": 1,
        "RHE": 14,
        "RI_ANDE": 1,
    }

    expected_slacks = {
        "RE": (7047612.5, "per_hour"),
        "RI_ANDE": (7047612.5, "per_hour"),
        "HQ": (flow, "per_hour"),
        "HV": (12383232595.12921, "per_unit"),
    }
    for prefix, (penalty, basis) in expected_slacks.items():
        for slack in slacks[prefix]:
            assert slack["penalty"] == pytest.approx(penalty, rel=1e-12), prefix
            assert slack["penalty_basis"] == basis, prefix

    rhe = slacks["RHE"]
    assert all(slack["penalty_basis"] == "per_unit" for slack in rhe)
    assert all(slack["penalty"] == 2400.0 for slack in rhe)

    assert all(
        s["penalty"] == hydro["evaporation_violation_cost"] for s in slacks["HQ"]
    )
    assert all(
        s["penalty"] == hydro["storage_violation_below_cost"] for s in slacks["HV"]
    )

    assert config["modeling"]["inflow_non_negativity"]["method"] == "penalty"


def test_decomp_mini_blank_he_penalty_takes_the_largest_deficit_big_m(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    dadger = deck / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    for old, new in (_BLANK_HE_109, _RAISED_CD_3):
        assert len(old) == len(new)
        assert text.count(old) == 1
        text = text.replace(old, new)
    dadger.write_text(text, encoding="latin-1")

    dst = tmp_path / "converted"
    report = convert_decomp_case(deck, dst, force=True)

    constraints = json.loads(
        (dst / "constraints" / "generic_constraints.json").read_text(encoding="utf-8")
    )["constraints"]
    slack = {c["name"]: c["slack"] for c in constraints if c["name"].startswith("RHE_")}
    assert slack["RHE_109"] == {
        "enabled": True,
        "penalty": 8500050.0,
        "penalty_basis": "per_unit",
    }
    for name in (
        "RHE_100",
        "RHE_101",
        "RHE_105",
        "RHE_106",
        "RHE_108",
        "RHE_112",
        "RHE_113",
        "RHE_114",
        "RHE_115",
        "RHE_118",
        "RHE_119",
        "RHE_122",
        "RHE_123",
    ):
        assert slack[name]["penalty"] == 2400.0, name
        assert slack[name]["penalty_basis"] == "per_unit", name

    defaulted = [
        d for d in report.diagnostics if d.code == "decomp-rhe-default-penalty"
    ]
    assert len(defaulted) == 1
    assert defaulted[0].table is not None
    assert defaulted[0].table.rows == [[109, "missing", "8.50005e+06"]]


def test_decomp_mini_halves_exchange_only_on_lines_touching_marketless_buses(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True)

    buses = json.loads((dst / "system" / "buses.json").read_text(encoding="utf-8"))[
        "buses"
    ]
    lines = json.loads((dst / "system" / "lines.json").read_text(encoding="utf-8"))[
        "lines"
    ]
    marketless = {b["id"] for b in buses if "deficit_segments" not in b}
    assert all(
        ("exchange_cost" in line)
        == (line["source_bus_id"] in marketless or line["target_bus_id"] in marketless)
        for line in lines
    )
    assert any("exchange_cost" in line for line in lines)
    assert any("exchange_cost" not in line for line in lines)


#: decomp_mini's one ``NW`` plant: no initial volume, run-of-river, draining
#: into SALTO.
_ESTRELA = 260
_NW_CASE_FILES = ("boundary_conditions.json",)
_NW_CASE_DIRS = ("system", "scenarios", "constraints")


def _hydros(case_dir: Path) -> list[dict]:
    return json.loads(
        (case_dir / "system" / "hydros.json").read_text(encoding="utf-8")
    )["hydros"]


def _hydro_named(hydros: list[dict], name: str) -> dict:
    (hydro,) = [h for h in hydros if h["name"] == name]
    return hydro


def test_decomp_mini_converts_estrela_as_a_dormant_hydro(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    report = convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    hydros = _hydros(dst)
    estrela = _hydro_named(hydros, "ESTRELA")
    salto = _hydro_named(hydros, "SALTO")
    id_map = decomp_mini_case.id_map
    assert id_map.dormant_hydro_codes == (_ESTRELA,)
    assert [h["id"] for h in hydros] == list(id_map.hydro_codes)
    assert estrela["id"] == id_map.hydro_id(_ESTRELA)
    assert estrela["entry_stage_id"] == len(decomp_mini_case.calendar)
    assert estrela["operational_start_date"] == "2027-06-01"
    assert estrela["downstream_id"] == salto["id"]
    assert "entry_stage_id" not in salto

    boundary = json.loads(
        (dst / "boundary_conditions.json").read_text(encoding="utf-8")
    )
    storage = {e["hydro_id"]: e["storage_hm3"] for e in boundary["hydros"]}
    assert storage[id_map.hydro_id(_ESTRELA)] == 0.0
    assert estrela["reservoir"]["min_storage_hm3"] == 0.0
    (held,) = [d for d in report.diagnostics if d.code == "hydro-dormant-storage-held"]
    assert held.table is not None
    assert [row[0] for row in held.table.rows] == [_ESTRELA]


def test_decomp_mini_gives_each_plant_its_registered_start_date(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    thermals = json.loads(
        (dst / "system" / "thermals.json").read_text(encoding="utf-8")
    )["thermals"]
    thermal_dates = {t["name"]: t["operational_start_date"] for t in thermals}
    itaipu = _hydro_named(_hydros(dst), "ITAIPU")
    assert itaipu["operational_start_date"] == "1989-04-01"
    assert thermal_dates["ANGRA 1"] == "1985-01-01"
    assert thermal_dates["W.ARJONA"] == "2021-07-10"


def test_decomp_mini_geometry_covers_every_declared_storage_range(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    assert geometry_gaps(dst) == []


def test_decomp_mini_hydro_bounds_carry_the_ti_withdrawal_at_its_stage_rows(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    withdrawal = bounds_conv.convert_irrigation_withdrawal(
        decomp_mini_case, decomp_mini_case.id_map
    )
    assert withdrawal is not None
    expected = {
        (row["hydro_id"], row["stage_id"]): row["water_withdrawal_m3s"]
        for row in withdrawal.to_pylist()
    }
    rows = pq.read_table(dst / "constraints" / "hydro_bounds.parquet").to_pylist()
    carried = [row for row in rows if row["water_withdrawal_m3s"] is not None]

    assert expected
    assert len(carried) == len(expected)
    assert {
        (row["hydro_id"], row["stage_id"]): row["water_withdrawal_m3s"]
        for row in carried
    } == expected
    assert {row["block_id"] for row in carried} == {None}


def test_decomp_mini_anchors_estrela_on_its_reference_volume_not_its_empty_start(
    decomp_mini_case: DecompCase,
) -> None:
    effective, _ = build_effective_cadastro(
        decomp_mini_case.dadger, decomp_mini_case.hidr, decomp_mini_case.calendar
    )

    anchors = converted_initial_volumes(decomp_mini_case, effective=effective)

    reference = float(decomp_mini_case.hidr.loc[_ESTRELA, "volume_referencia"])
    assert reference > 0.0
    assert anchors[_ESTRELA] == pytest.approx(reference)


def test_decomp_mini_writes_no_operation_bounds_for_estrela(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    with dx.collect() as collected:
        convert_decomp_case(decomp_mini_deck, dst, force=True)

    estrela = _hydro_named(_hydros(dst), "ESTRELA")["id"]
    for name in ("hydro_bounds", "hydro_unit_group_bounds"):
        table = pq.read_table(dst / "constraints" / f"{name}.parquet")
        assert estrela not in table.column("hydro_id").to_pylist()

    models = json.loads(
        (dst / "system" / "hydro_production_models.json").read_text(encoding="utf-8")
    )["production_models"]
    (model,) = [m for m in models if m["hydro_id"] == estrela]
    assert [r["model"] for r in model["stage_ranges"]] == ["constant_productivity"]
    productivity = pq.read_table(
        dst / "system" / "hydro_energy_productivity.parquet"
    ).to_pylist()
    assert estrela in {row["hydro_id"] for row in productivity}

    listing = {
        "decomp-coupling-only-plants-excluded",
        "decomp-runofriver-outflow-relaxed",
    }
    for diagnostic in collected:
        if diagnostic.code in listing and diagnostic.table is not None:
            assert _ESTRELA not in [row[0] for row in diagnostic.table.rows]


def test_an_nw_plant_missing_from_hidr_stops_the_conversion_naming_it(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    dadger = deck / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    marked = f"UH  {_ESTRELA}  10 "
    assert text.count(marked) == 1
    dadger.write_text(text.replace(marked, "UH  321  10 "), encoding="latin-1")

    with pytest.raises(FieldParseError, match="plant 321 is not in the hydro registry"):
        convert_decomp_case(deck, tmp_path / "converted", force=True)


def _with_reversed_uh_lines(deck: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "reversed"
    shutil.copytree(deck, copy)
    dadger = copy / "dadger.rv2"
    lines = dadger.read_text(encoding="latin-1").splitlines(keepends=True)
    slots = [i for i, line in enumerate(lines) if line.startswith("UH ")]
    uh_lines = [lines[i] for i in slots]
    for slot, line in zip(slots, reversed(uh_lines), strict=True):
        lines[slot] = line
    assert uh_lines != [lines[i] for i in slots]
    dadger.write_text("".join(lines), encoding="latin-1")
    return copy


def test_uh_row_order_does_not_change_the_converted_case(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    reversed_deck = _with_reversed_uh_lines(decomp_mini_deck, tmp_path)
    base_dst = tmp_path / "base"
    reversed_dst = tmp_path / "reversed_case"
    convert_decomp_case(decomp_mini_deck, base_dst, force=True)
    convert_decomp_case(reversed_deck, reversed_dst, force=True)

    files = [Path(name) for name in _NW_CASE_FILES] + [
        path.relative_to(base_dst)
        for directory in _NW_CASE_DIRS
        for path in sorted((base_dst / directory).rglob("*"))
        if path.is_file()
    ]
    assert len(files) > len(_NW_CASE_FILES)
    for relative in files:
        assert (reversed_dst / relative).read_bytes() == (
            base_dst / relative
        ).read_bytes(), relative


_HYDRO_INFLOW_LAG = 1
#: The writer numbers the inflow-lag slots it reserves by lag order from 1.
_LAG_DEPTH_1_SUBINDEX = 1
_SALTO = 262


@requires_novomodelo_python
@requires_writer_binding
def test_boundary_cuts_bind_the_dormant_nw_plant_and_the_case_runs(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    case_dir = tmp_path / "case"
    convert_decomp_case(decomp_mini_deck, case_dir, force=True)
    case = DecompCase.from_directory(decomp_mini_deck)
    assert _ESTRELA in case.id_map.dormant_hydro_codes
    estrela = case.id_map.hydro_id(_ESTRELA)

    manifest = bootstrap_terminal_manifest(case_dir, work_dir=tmp_path / "work")

    lag_estrela = (-0.5,) + (0.0,) * 11
    cuts = make_boundary_cuts(
        (_ESTRELA, _SALTO),
        (
            make_cut_record(
                pi_varm=(0.0, 0.0), pi_qafl=(lag_estrela, (0.0,) * 12), rhs=1.0e6
            ),
        ),
    )

    effective, _ = build_effective_cadastro(case.dadger, case.hidr, case.calendar)
    couplings = resolve_couplings(
        (_ESTRELA, _SALTO),
        case.id_map,
        effective,
        read_complexo_components(case.dadger),
        past_case_fillings=(),
    ).couplings
    assert [c.plant_index for c in couplings if c.hydro_id == estrela] == [0]

    policy = synthetic_roundtrip(
        case_dir / "boundary",
        cuts,
        manifest,
        case.id_map,
        stage_id=cuts.boundary_stage,
        couplings=couplings,
        inflow_lag_depth=1,
    )
    (terminal,) = policy["stage_cuts"]
    slots = [
        (slot["entity_type"], slot["entity_id"], slot["subindex"])
        for slot in terminal["entity_manifest"]
    ]
    position = slots.index((_HYDRO_INFLOW_LAG, estrela, _LAG_DEPTH_1_SUBINDEX))
    (cut,) = terminal["cuts"]
    assert cut["coefficients"][position] != 0.0

    config = json.loads((case_dir / "config.json").read_text(encoding="utf-8"))
    boundary_conditions = json.loads(
        (case_dir / "boundary_conditions.json").read_text(encoding="utf-8")
    )
    _patch_policy_boundary(CaseWriter(case_dir), config)

    result = novomodelo.io.validate(str(case_dir))
    assert result["valid"] is True
    assert result["errors"] == []

    output_dir = case_dir / "output"
    novomodelo.run.run(
        str(case_dir),
        output_dir=str(output_dir),
        config_overrides={
            "training.stopping_rules": [{"type": "iteration_limit", "limit": 1}],
            "simulation.enabled": True,
        },
    )

    operation = read_novomodelo_hydro_block_operation(output_dir)
    rows = operation.filter(operation["hydro_id"] == estrela).to_dicts()
    assert rows
    stored = {e["hydro_id"]: e["storage_hm3"] for e in boundary_conditions["hydros"]}
    assert stored[estrela] == 0.0
    for row in rows:
        assert row["turbined_m3s"] == 0.0
        assert row["generation_mw"] == 0.0
        assert row["storage_initial_hm3"] == pytest.approx(stored[estrela], abs=1e-6)
        assert row["storage_final_hm3"] == pytest.approx(stored[estrela], abs=1e-6)


_SALTO_AUXILIARY = CouplingAuxiliary(
    plant_code=_SALTO,
    hydro_id=1262,
    name="ACOPL-262 SALTO",
    plant_index=0,
    coupling_posto=262,
    operation_posto=262,
    shift_m3s=3.0,
    terminal_inflows_m3s=(5.0, 3.0),
    max_gap_m3s=3.0,
)

#: Every case file whose hydro rows an auxiliary coupling plant joins.
_AUXILIARY_FILES = (
    "system/hydros.json",
    "system/hydro_production_models.json",
    "system/hydro_energy_productivity.parquet",
    "boundary_conditions.json",
    "scenarios/inflow_seasonal_stats.parquet",
    "scenarios/external_inflow_scenarios.parquet",
)


@contextmanager
def _deck_planning_the_salto_auxiliary() -> Generator[None]:
    """The deck has cut files, and the planner finds ``_SALTO_AUXILIARY``."""
    with (
        patch.object(
            DecompFiles,
            "boundary_cut_files",
            return_value=(Path("cortesh.dat"), Path("cortes.dat")),
        ),
        patch(
            "novomodelo_bridge.decomp.fcf.coupling.read_cortesh",
            return_value=SimpleNamespace(plant_codes=(_SALTO,)),
        ),
        patch(
            "novomodelo_bridge.decomp.fcf.coupling.plan_coupling_auxiliaries",
            return_value=(_SALTO_AUXILIARY,),
        ),
    ):
        yield


def _auxiliary_ids(case_dir: Path) -> dict[str, set[int]]:
    def document(name: str, key: str, id_key: str) -> list[int]:
        doc = json.loads((case_dir / name).read_text(encoding="utf-8"))
        return [entry[id_key] for entry in doc[key]]

    def column(name: str) -> list[int]:
        return pq.read_table(case_dir / name).column("hydro_id").to_pylist()

    ids = {
        "system/hydros.json": document("system/hydros.json", "hydros", "id"),
        "system/hydro_production_models.json": document(
            "system/hydro_production_models.json", "production_models", "hydro_id"
        ),
        "boundary_conditions.json": document(
            "boundary_conditions.json", "hydros", "hydro_id"
        ),
        **{
            name: column(name) for name in _AUXILIARY_FILES if name.endswith(".parquet")
        },
    }
    return {
        name: {hydro_id for hydro_id in found if is_coupling_auxiliary(hydro_id)}
        for name, found in ids.items()
    }


@pytest.mark.parametrize(
    ("boundary_fcf", "expected"),
    [(True, {_SALTO_AUXILIARY.hydro_id}), (False, set())],
    ids=["with_boundary_fcf", "without_boundary_fcf"],
)
def test_convert_decomp_case_writes_the_planned_auxiliary_into_every_case_file(
    decomp_mini_deck: Path, tmp_path: Path, boundary_fcf: bool, expected: set[int]
) -> None:
    dst = tmp_path / "converted"
    fcf_inputs = FcfInputs()

    with _deck_planning_the_salto_auxiliary():
        report = convert_decomp_case(
            decomp_mini_deck,
            dst,
            force=True,
            boundary_fcf=boundary_fcf,
            fcf_inputs_out=fcf_inputs,
        )

    assert _auxiliary_ids(dst) == dict.fromkeys(_AUXILIARY_FILES, expected)
    assert fcf_inputs.coupling_auxiliaries == (
        (_SALTO_AUXILIARY,) if boundary_fcf else ()
    )
    boundary_hydros = json.loads(
        (dst / "boundary_conditions.json").read_text(encoding="utf-8")
    )["hydros"]
    inflows = {
        entry["hydro_id"]: entry.get("recent_inflows", []) for entry in boundary_hydros
    }
    auxiliary_windows = inflows.get(_SALTO_AUXILIARY.hydro_id, [])
    assert len(auxiliary_windows) == (13 if boundary_fcf else 0)
    assert {w["value_m3s"] for w in auxiliary_windows} == (
        {0.0} if boundary_fcf else set()
    )
    assert list(inflows) == sorted(inflows)
    for windows in inflows.values():
        assert windows == sorted(windows, key=lambda w: w["start_date"])
    noted = "boundary-fcf-coupling-auxiliary-plants" in {
        diagnostic.code for diagnostic in report.diagnostics
    }
    assert noted is boundary_fcf


@requires_novomodelo_python
def test_a_case_with_a_coupling_auxiliary_validates(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    with _deck_planning_the_salto_auxiliary():
        convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


#: A marker on the artificial posto 300's pre-study observations, which the deck
#: gives as 0.
_POSTO_300_MARKER = 123.0


class _MarkedPosto300:
    """An inflow file whose pre-study observations carry
    ``_POSTO_300_MARKER`` on posto 300."""

    def __init__(self, vazoes: Vazoes) -> None:
        self._vazoes = vazoes
        mensais, semanais = vazoes.observacoes_mensais, vazoes.observacoes_semanais
        assert mensais is not None and semanais is not None
        self.observacoes_mensais = mensais.assign(**{"300": _POSTO_300_MARKER})
        self.observacoes_semanais = semanais.assign(**{"300": _POSTO_300_MARKER})

    def __getattr__(self, name: str) -> object:
        return getattr(self._vazoes, name)


def test_a_plant_with_numpos_and_no_nposnw_reads_its_recent_inflows_on_the_numpos_posto(
    decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    real_read = Vazoes.read
    dst = tmp_path / "converted"

    with patch.object(
        Vazoes, "read", side_effect=lambda path: _MarkedPosto300(real_read(path))
    ):
        convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    boundary_hydros = json.loads(
        (dst / "boundary_conditions.json").read_text(encoding="utf-8")
    )["hydros"]
    windows = {entry["hydro_id"]: entry["recent_inflows"] for entry in boundary_hydros}
    itiquira_ii, henry_borden = (
        decomp_mini_case.id_map.hydro_id(c) for c in (305, 119)
    )
    # Itiquira II has AC NUMPOS 300 and no AC NPOSNW, so it takes posto 300
    # instead of its hidr.dat posto; Henry Borden's AC NPOSNW 318 wins over its
    # own AC NUMPOS 300.
    assert {w["value_m3s"] for w in windows[itiquira_ii]} == {_POSTO_300_MARKER}
    assert _POSTO_300_MARKER not in {w["value_m3s"] for w in windows[henry_borden]}


#: The plant ``write_filling_overlay`` starts at 60 hm³ of dead volume.
_CAMARGOS = 1


@pytest.fixture(scope="module")
def filling_overlay(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, ConversionReport]:
    root = tmp_path_factory.mktemp("filling_overlay")
    dst = root / "converted"
    report = convert_decomp_case(
        write_filling_overlay(root / "deck"), dst, force=True, boundary_fcf=False
    )
    return dst, report


@requires_novomodelo_python
def test_decomp_filling_overlay_converts_and_validates(tmp_path: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_decomp_case(write_filling_overlay(tmp_path / "deck"), dst, force=True)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []


def test_decomp_filling_overlay_starts_camargos_in_filling_storage(
    tmp_path: Path,
    decomp_mini_case: DecompCase,
    filling_overlay: tuple[Path, ConversionReport],
) -> None:
    dadger = Dadger.read(str(write_filling_overlay(tmp_path / "deck") / "dadger.rv2"))
    uh = dadger.uh(df=True)
    (camargos_uh,) = uh[uh["codigo_usina"] == _CAMARGOS].to_dict("records")
    assert camargos_uh["estagio_inicio_producao"] == 3.0
    assert camargos_uh["volume_morto_inicial"] == 60.0
    assert len(dadger.vm(codigo_usina=_CAMARGOS, df=True)) == 1
    assert len(dadger.df_(codigo_usina=_CAMARGOS, df=True)) == 1

    dst, _ = filling_overlay
    boundary = json.loads(
        (dst / "boundary_conditions.json").read_text(encoding="utf-8")
    )
    hydro_id = decomp_mini_case.id_map.hydro_id(_CAMARGOS)
    (seed,) = [e for e in boundary["hydros"] if e["hydro_id"] == hydro_id]
    camargos = _hydro_named(_hydros(dst), "CAMARGOS")
    assert seed["storage_hm3"] == 60.0
    assert seed["storage_hm3"] < camargos["reservoir"]["min_storage_hm3"]


def test_decomp_filling_overlay_enters_camargos_at_its_uh_field_7_stage(
    filling_overlay: tuple[Path, ConversionReport],
) -> None:
    dst, _ = filling_overlay

    camargos = _hydro_named(_hydros(dst), "CAMARGOS")

    assert camargos["entry_stage_id"] == 2
    assert camargos["filling"] == {"start_stage_id": 0, "filling_min_rate_m3s": 0.0}
    assert camargos["operational_start_date"] == "1960-01-01"


def test_decomp_filling_overlay_writes_the_vm_rates_beside_the_ti_withdrawal(
    decomp_mini_case: DecompCase, filling_overlay: tuple[Path, ConversionReport]
) -> None:
    dst, _ = filling_overlay
    hydro_id = decomp_mini_case.id_map.hydro_id(_CAMARGOS)

    rows = pq.read_table(dst / "constraints" / "hydro_bounds.parquet").to_pylist()
    rated = {
        (row["hydro_id"], row["stage_id"]): row
        for row in rows
        if row["filling_min_rate_m3s"] is not None
    }

    assert set(rated) == {(hydro_id, 0), (hydro_id, 1)}
    for row in rated.values():
        assert row["block_id"] is None
        assert row["filling_min_rate_m3s"] == 60.0
        assert row["water_withdrawal_m3s"] == 0.4


def test_decomp_filling_overlay_floors_the_filling_stages_at_the_df_outflow(
    decomp_mini_deck: Path,
    decomp_mini_case: DecompCase,
    filling_overlay: tuple[Path, ConversionReport],
    tmp_path: Path,
) -> None:
    dst, _ = filling_overlay
    own = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, own, force=True, boundary_fcf=False)
    hydro_id = decomp_mini_case.id_map.hydro_id(_CAMARGOS)

    def floors(case_dir: Path) -> dict[tuple[int, int | None], float]:
        rows = pq.read_table(case_dir / "constraints" / "hydro_bounds.parquet")
        return {
            (row["stage_id"], row["block_id"]): row["min_outflow_m3s"]
            for row in rows.to_pylist()
            if row["hydro_id"] == hydro_id
            and row["stage_id"] < 2
            and row["min_outflow_m3s"] is not None
        }

    mini_floors = floors(own)
    assert mini_floors
    assert floors(dst) == {key: max(10.0, v) for key, v in mini_floors.items()}


def test_decomp_filling_overlay_df_above_the_deck_floor_raises_the_filling_stages(
    decomp_mini_case: DecompCase, tmp_path: Path
) -> None:
    deck = write_filling_overlay(tmp_path / "deck")
    dadger = deck / "dadger.rv2"
    lines = dadger.read_bytes().decode("latin-1").splitlines(keepends=True)
    (index,) = (i for i, line in enumerate(lines) if line.startswith("DF    1 "))
    lines[index] = "DF    1    50.  50.\n"
    dadger.write_bytes("".join(lines).encode("latin-1"))
    dst = tmp_path / "converted"
    convert_decomp_case(deck, dst, force=True, boundary_fcf=False)
    hydro_id = decomp_mini_case.id_map.hydro_id(_CAMARGOS)

    rows = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
    floors = {
        (row["stage_id"], row["min_outflow_m3s"])
        for row in rows.to_pylist()
        if row["hydro_id"] == hydro_id
        and row["stage_id"] < 3
        and row["min_outflow_m3s"] is not None
    }

    assert floors == {(0, 50.0), (1, 50.0), (2, 34.0)}


def test_decomp_filling_overlay_lists_camargos_as_filling(
    filling_overlay: tuple[Path, ConversionReport],
) -> None:
    _, report = filling_overlay

    (plant,) = [d for d in report.diagnostics if d.code == "decomp-filling-plant"]

    assert plant.table is not None
    assert plant.table.rows == [[_CAMARGOS, "CAMARGOS", 2, 60.0, 120.0]]
    assert "decomp-dead-volume-filling-unconverted" not in {
        d.code for d in report.diagnostics
    }


def test_decomp_mini_hydro_bounds_have_no_filling_rate_column(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "converted"
    convert_decomp_case(decomp_mini_deck, dst, force=True, boundary_fcf=False)

    names = pq.read_schema(dst / "constraints" / "hydro_bounds.parquet").names

    assert "filling_min_rate_m3s" not in names
