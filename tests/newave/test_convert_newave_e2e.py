"""End-to-end tests of the NEWAVE conversion track on the committed mini deck.

Each test reads a case the real ``convert_newave_case`` writes from
``tests/decks/newave_mini/``. The tests marked ``requires_novomodelo_python``
are tier 2 (they need the ``novomodelo-python`` wheel, no solver binary): they
also run the real ``novomodelo.io.validate`` on the produced case, so a
schema-shape regression that makes converted output unloadable fails CI
instead of passing silently. The others are tier 1.

The ``study_months`` tests convert the same deck once per study length and pin
what a shortened study repeats, freezes and keeps against the default case. The
``post_study_months`` tests do the same per post-study length, against the default
case and against a copy of the deck that carries the length in ``dger.dat``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from inewave.newave import Dger

from novomodelo_bridge.core.conversion import ConversionReport
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.horizon import StudyHorizon, study_horizon
from novomodelo_bridge.newave.pipeline import convert_newave_case
from tests.conftest import (
    NEWAVE_MINI_DECK,
    FloatDigitsKwargs,
    case_json_floats,
    geometry_gaps,
    requires_bus_deficit_overrides,
    requires_novomodelo_python,
    write_cut_months_overlay,
    write_dormant_overlay,
    write_micropenalties_overlay,
    write_post_study_copy,
    write_rhq_overlay,
    write_vazmaxt_overlay,
)

_BUS_DEFICIT_OVERRIDES = "constraints/penalty_overrides_bus_deficit.parquet"


@requires_novomodelo_python
def test_newave_mini_deck_converts_and_validates(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []

    # CaseWriter byte format: a single trailing newline.
    assert (dst / "config.json").read_text(encoding="utf-8").endswith("\n")


@requires_novomodelo_python
def test_newave_mini_deck_with_a_historical_final_simulation_validates(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    deck = tmp_path / "deck"
    shutil.copytree(newave_mini_deck, deck)
    dger = deck / "dger.dat"
    lines = dger.read_bytes().split(b"\n")
    (row,) = [
        i for i, line in enumerate(lines) if line.startswith(b"TIPO SIMUL. FINAL")
    ]
    # dger.dat is fixed-width: the final-simulation option sits in column 25.
    assert lines[row][24:25] == b"1"
    lines[row] = lines[row][:24] + b"2" + lines[row][25:]
    dger.write_bytes(b"\n".join(lines))

    dst = tmp_path / "converted"
    convert_newave_case(deck, dst)

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert config["simulation"]["selection"] == {"method": "replay"}
    assert config["modeling"]["inflow_residual"] == {"distribution": "lognormal_3p"}
    result = novomodelo.io.validate(str(dst))
    assert result["errors"] == []
    assert result["valid"] is True


@pytest.mark.parametrize(
    ("kwargs", "digits"), [({"float_digits": 4}, 4), ({}, 15)], ids=["4", "default"]
)
def test_newave_mini_deck_writes_json_floats_at_requested_digits(
    newave_mini_deck: Path, tmp_path: Path, kwargs: FloatDigitsKwargs, digits: int
) -> None:
    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst, **kwargs)

    floats = case_json_floats(dst)
    assert floats
    assert all(value == float(f"{value:.{digits}g}") for value in floats)


def test_newave_mini_deck_fits_the_inflow_model_on_the_confhd_window(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    """The mini deck's confhd.dat gives every plant INIC.HIST 1931 and FIM HIST 2024."""
    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst)

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert config["estimation"]["history_years"] == {"from": 1931, "to": 2024}


@pytest.fixture(scope="module")
def converted_newave_mini_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mini deck converted once per module; tests must not mutate the case."""
    dst = tmp_path_factory.mktemp("newave_mini_case")
    convert_newave_case(NEWAVE_MINI_DECK, dst)
    return dst


def _read_rows(case: Path, relative: str) -> list[dict[str, Any]]:
    return pq.read_table(case / relative).to_pylist()


def _start_dates(case: Path, entity: str) -> dict[str, str]:
    plants = _read_json(case / "system" / f"{entity}.json")[entity]
    return {plant["name"]: plant["operational_start_date"] for plant in plants}


def test_newave_mini_deck_gives_each_plant_its_registered_start_date(
    converted_newave_mini_case: Path,
) -> None:
    hydros = _start_dates(converted_newave_mini_case, "hydros")
    thermals = _start_dates(converted_newave_mini_case, "thermals")

    assert hydros["CAMARGOS"] == "1960-01-01"
    assert hydros["ITAIPU"] == "1989-04-01"
    assert thermals["ANGRA 1"] == "1985-01-01"
    assert thermals["CORCOVADO 04"] == "2028-10-01"


def test_newave_mini_deck_writes_a_deficit_depth_per_real_bus_stage_block_and_tier(
    converted_newave_mini_case: Path,
) -> None:
    case = converted_newave_mini_case
    buses = _read_json(case / "system/buses.json")["buses"]
    stages = _read_json(case / "stages.json")["stages"]
    rows = _read_rows(case, _BUS_DEFICIT_OVERRIDES)
    mean_mw = {
        (row["bus_id"], row["stage_id"]): row["mean_mw"]
        for row in _read_rows(case, "scenarios/load_seasonal_stats.parquet")
    }
    factors = {
        (entry["bus_id"], entry["stage_id"], block["block_id"]): block["factor"]
        for entry in _read_json(case / "scenarios/load_factors.json")["load_factors"]
        for block in entry["block_factors"]
    }
    real_buses = {bus["id"] for bus in buses if len(bus["deficit_segments"]) == 2}
    [fictitious] = [bus["id"] for bus in buses if bus["name"] == "NOFICT1"]

    assert len(real_buses) == 4
    assert {row["bus_id"] for row in rows} == real_buses
    assert fictitious not in real_buses
    assert len(rows) == len(real_buses) * sum(len(s["blocks"]) for s in stages) * 2
    assert {
        (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
        for row in rows
    } == {
        (bus_id, stage["id"], block["id"], segment)
        for bus_id in real_buses
        for stage in stages
        for block in stage["blocks"]
        for segment in (0, 1)
    }
    for row in rows:
        if row["segment_index"] == 1:
            assert row["depth_mw"] is None
            continue
        bus_id, stage_id = row["bus_id"], row["stage_id"]
        factor = factors.get((bus_id, stage_id, row["block_id"]), 1.0)
        assert row["depth_mw"] == pytest.approx(
            0.05 * mean_mw[(bus_id, stage_id)] * factor, rel=1e-12
        )


def test_newave_mini_deck_prices_its_two_deficit_tiers_in_the_case_files(
    newave_mini_deck: Path, converted_newave_mini_case: Path
) -> None:
    case = converted_newave_mini_case
    buses = _read_json(case / "system/buses.json")["buses"]
    stages = _read_json(case / "stages.json")["stages"]
    study_months = NewaveCase.from_directory(newave_mini_deck).horizon.study_months
    study_stages = stages[:study_months]
    study_hours = sum(b["hours"] for s in study_stages for b in s["blocks"])
    mean_mw = {
        (row["bus_id"], row["stage_id"]): row["mean_mw"]
        for row in _read_rows(case, "scenarios/load_seasonal_stats.parquet")
    }
    real = [bus for bus in buses if bus["name"] != "NOFICT1"]
    [fictitious] = [bus for bus in buses if bus["name"] == "NOFICT1"]

    assert len(real) == 4
    for bus in real:
        study_mean = (
            sum(
                mean_mw[(bus["id"], stage["id"])]
                * sum(block["hours"] for block in stage["blocks"])
                for stage in study_stages
            )
            / study_hours
        )
        first, last = bus["deficit_segments"]
        assert [first["cost"], last["cost"]] == [3000.0, 8291.25]
        assert last["depth_mw"] is None
        assert first["depth_mw"] == pytest.approx(0.05 * study_mean, rel=1e-9)
    assert fictitious["deficit_segments"] == [{"depth_mw": None, "cost": 8291.25}]

    penalties = _read_json(case / "penalties.json")
    assert penalties["bus"]["deficit_segments"] == [{"cost": 3000.0, "depth_mw": None}]
    assert penalties["hydro"]["generation_violation_below_cost"] == 82912.5
    excess_costs = {
        row["excess_cost"]
        for row in _read_rows(case, "constraints/penalty_overrides_bus.parquet")
    }
    assert excess_costs == {8291.25}


@requires_novomodelo_python
@requires_bus_deficit_overrides
def test_newave_mini_deck_validates_with_its_deficit_depth_file(
    converted_newave_mini_case: Path,
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    assert (converted_newave_mini_case / _BUS_DEFICIT_OVERRIDES).is_file()

    result = novomodelo.io.validate(str(converted_newave_mini_case))
    assert result["valid"] is True
    assert result["errors"] == []


DECK_STUDY_MONTHS = 53
POST_STUDY_STAGES = 60
MANIFEST = "conversion_manifest.json"

# A (file, field) pair joins this map only when a quantity the shortened study
# derives itself explains the difference below the transition (the mean load
# behind the deficit depth, the stage transitions, the anticipated-dispatch
# truncation, the shist.dat range); its value names that quantity. Any other
# difference is a freeze or a window leaking into the study.
STUDY_PREFIX_ALLOWLIST: Mapping[tuple[str, str], str] = {}

# A case file's relative path joins this map only when a quantity the
# post-study option itself derives explains the difference from the copy of the
# deck that carries the same length; its value names that quantity.
POST_STUDY_ORACLE_ALLOWLIST: Mapping[str, str] = {}

# Case id -> (study months, post-study months, non-negative stage count).
POST_STUDY_STAGE_COUNTS: Mapping[str, tuple[int | None, int, int]] = {
    "q-zero": (None, 0, 53),
    "q-cut": (None, 24, 77),
    "q-cut-part-year": (None, 18, 71),
    "q-added": (None, 120, 173),
    "q-added-part-year": (None, 66, 119),
    "both": (36, 24, 60),
}


class _StudyCase(NamedTuple):
    dst: Path
    report: ConversionReport


@pytest.fixture(scope="module")
def converted(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., _StudyCase]:
    cases: dict[tuple[str, int | None, int | None], _StudyCase] = {}

    def convert(
        deck: str,
        study_months: int | None = None,
        post_study_months: int | None = None,
    ) -> _StudyCase:
        key = (deck, study_months, post_study_months)
        if key not in cases:
            root = tmp_path_factory.mktemp("converted")
            match deck:
                case "mini":
                    src = NEWAVE_MINI_DECK
                case "cut-months":
                    src = write_cut_months_overlay(root / "deck")
                case "vazmaxt":
                    src = write_vazmaxt_overlay(root / "deck")
                case "rhq":
                    src = write_rhq_overlay(root / "deck")
                case "micropenalties":
                    src = write_micropenalties_overlay(root / "deck")
                case _ if deck.startswith("copy-"):
                    src = write_post_study_copy(
                        root / "deck", int(deck.removeprefix("copy-"))
                    )
                case _:
                    raise ValueError(f"unknown deck {deck!r}")
            dst = root / "case"
            cases[key] = _StudyCase(
                dst,
                convert_newave_case(
                    src,
                    dst,
                    study_months=study_months,
                    post_study_months=post_study_months,
                ),
            )
        return cases[key]

    return convert


@pytest.fixture(scope="module")
def study_months_cases(
    converted: Callable[..., _StudyCase],
) -> dict[int | None, _StudyCase]:
    return {
        study_months: converted("mini", study_months)
        for study_months in (None, DECK_STUDY_MONTHS, 36, 12)
    }


def _horizon(
    study_months: int | None, post_study_months: int | None = None
) -> StudyHorizon:
    dger = Dger.read(str(NEWAVE_MINI_DECK / "dger.dat"))
    return study_horizon(
        dger, study_months=study_months, post_study_months=post_study_months
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _case_files(root: Path) -> list[Path]:
    return sorted(
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and path.name != MANIFEST
    )


def _diagnostic_triples(report: ConversionReport) -> list[tuple[str, str, str]]:
    return sorted((d.code, d.severity.value, d.summary) for d in report.diagnostics)


def _assert_same_file(left: Path, right: Path, rel: Path) -> None:
    if rel.suffix == ".parquet":
        assert pq.read_table(left).equals(pq.read_table(right)), f"{rel} differs"
    else:
        assert left.read_text(encoding="utf-8") == right.read_text(encoding="utf-8"), (
            f"{rel} differs"
        )


def _line_id(dst: Path, source_bus: str, target_bus: str) -> int:
    names = {
        bus["id"]: bus["name"]
        for bus in _read_json(dst / "system" / "buses.json")["buses"]
    }
    (line,) = (
        line
        for line in _read_json(dst / "system" / "lines.json")["lines"]
        if (names[line["source_bus_id"]], names[line["target_bus_id"]])
        == (source_bus, target_bus)
    )
    return int(line["id"])


def _base_direct_mw(dst: Path, line_id: int) -> dict[int, float]:
    rows = _read_rows(dst, "constraints/line_bounds.parquet")
    return {
        row["stage_id"]: row["direct_mw"]
        for row in rows
        if row["line_id"] == line_id and row["block_id"] is None
    }


def _load_means(dst: Path) -> dict[tuple[int, int], float]:
    rows = _read_rows(dst, "scenarios/load_seasonal_stats.parquet")
    return {(row["bus_id"], row["stage_id"]): row["mean_mw"] for row in rows}


def _entity_ids(dst: Path, entity: str) -> list[int]:
    return [
        item["id"] for item in _read_json(dst / "system" / f"{entity}.json")[entity]
    ]


def _records_with_stage_id(node: object) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if "stage_id" in node:
            yield node
        else:
            for value in node.values():
                yield from _records_with_stage_id(value)
    elif isinstance(node, list):
        for value in node:
            yield from _records_with_stage_id(value)


def _study_prefix(
    path: Path, study_months: int, dropped: frozenset[str]
) -> pa.Table | list[dict[str, Any]] | None:
    if path.suffix == ".parquet":
        table = pq.read_table(path)
        if "stage_id" not in table.column_names:
            return None
        below = table.filter(pc.field("stage_id") < study_months)
        return below.drop_columns(sorted(dropped))
    doc = _read_json(path)
    if path.name == "stages.json":
        records, key = doc["stages"], "id"
    else:
        records, key = list(_records_with_stage_id(doc)), "stage_id"
        if not records:
            return None
    return [
        {field: value for field, value in record.items() if field not in dropped}
        for record in records
        if record[key] < study_months
    ]


def test_study_months_at_the_deck_length_matches_the_default(
    study_months_cases: dict[int | None, _StudyCase],
) -> None:
    default = study_months_cases[None]
    at_deck_length = study_months_cases[DECK_STUDY_MONTHS]

    files = _case_files(default.dst)
    assert files == _case_files(at_deck_length.dst)
    for rel in files:
        _assert_same_file(default.dst / rel, at_deck_length.dst / rel, rel)
    assert _diagnostic_triples(at_deck_length.report) == _diagnostic_triples(
        default.report
    )


@pytest.mark.parametrize("study_months", [12, 36])
def test_study_months_shortens_the_stage_count(
    study_months_cases: dict[int | None, _StudyCase], study_months: int
) -> None:
    case = study_months_cases[study_months]

    stages = _read_json(case.dst / "stages.json")["stages"]
    non_negative = [stage for stage in stages if stage["id"] >= 0]
    assert len(non_negative) == study_months + POST_STUDY_STAGES
    assert case.report.stage_count == len(non_negative)


def test_study_months_repeats_the_window_in_the_post_study_market(
    study_months_cases: dict[int | None, _StudyCase],
) -> None:
    horizon = _horizon(36)
    shortened = _load_means(study_months_cases[36].dst)
    default = _load_means(study_months_cases[None].dst)
    buses = {bus for bus, _ in shortened}
    post_study = range(horizon.study_months, horizon.total_stages)

    for stage in post_study:
        source = horizon.post_study_source_stage(stage, seasonalize=True)
        assert source is not None
        for bus in buses:
            assert shortened[bus, stage] == shortened[bus, source]
    assert any(
        shortened[bus, stage] != default[bus, stage]
        for bus in buses
        for stage in post_study
    )


def test_study_months_freezes_the_interchange_at_the_transition(
    study_months_cases: dict[int | None, _StudyCase],
) -> None:
    # The deck raises the NORDESTE to NOFICT1 limit to 7500 MW at stage 35, the
    # last study stage of the shortened case, and to 7800 MW at stage 47.
    shortened_dst = study_months_cases[36].dst
    default_dst = study_months_cases[None].dst
    shortened = _base_direct_mw(
        shortened_dst, _line_id(shortened_dst, "NORDESTE", "NOFICT1")
    )
    default = _base_direct_mw(default_dst, _line_id(default_dst, "NORDESTE", "NOFICT1"))

    assert {shortened[stage] for stage in range(36, 36 + POST_STUDY_STAGES)} == {7500.0}
    assert {
        default[stage]
        for stage in range(DECK_STUDY_MONTHS, DECK_STUDY_MONTHS + POST_STUDY_STAGES)
    } == {7800.0}


def test_study_months_keeps_the_entity_ids(
    study_months_cases: dict[int | None, _StudyCase],
) -> None:
    for entity in ("hydros", "thermals", "lines", "non_controllable_sources"):
        default_ids = _entity_ids(study_months_cases[None].dst, entity)
        assert default_ids
        assert _entity_ids(study_months_cases[36].dst, entity) == default_ids, entity


def test_study_months_keeps_the_study_prefix(
    study_months_cases: dict[int | None, _StudyCase],
) -> None:
    default_dst = study_months_cases[None].dst
    shortened_dst = study_months_cases[36].dst

    compared: list[Path] = []
    for rel in _case_files(default_dst):
        dropped = frozenset(
            field for file, field in STUDY_PREFIX_ALLOWLIST if file == rel.as_posix()
        )
        expected = _study_prefix(default_dst / rel, 36, dropped)
        if expected is None:
            continue
        actual = _study_prefix(shortened_dst / rel, 36, dropped)
        assert actual is not None
        if isinstance(expected, pa.Table):
            assert isinstance(actual, pa.Table)
            assert actual.equals(expected), f"{rel} differs below stage 36"
        else:
            assert actual == expected, f"{rel} differs below stage 36"
        compared.append(rel)
    assert compared


@requires_novomodelo_python
@pytest.mark.parametrize("study_months", [12, 36])
def test_study_months_mini_deck_validates(
    study_months_cases: dict[int | None, _StudyCase], study_months: int
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    result = novomodelo.io.validate(str(study_months_cases[study_months].dst))
    assert result["valid"] is True
    assert result["errors"] == []


@requires_novomodelo_python
def test_study_months_overlay_validates(tmp_path: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "case"
    convert_newave_case(write_dormant_overlay(tmp_path / "deck"), dst, study_months=36)
    hydro_ids = {
        hydro["name"]: hydro["id"]
        for hydro in _read_json(dst / "system" / "hydros.json")["hydros"]
    }

    result = novomodelo.io.validate(str(dst))

    assert result["valid"] is True
    assert result["errors"] == []
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['FOZ DO PRATA']}"
    ]
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['ESTRELA']}"
    ]


@pytest.fixture(scope="module")
def cut_months_case(converted: Callable[..., _StudyCase]) -> Path:
    return converted("cut-months", None, 12).dst


def test_cut_months_overlay_writes_the_never_operating_encodings(
    cut_months_case: Path,
) -> None:
    stages = _read_json(cut_months_case / "stages.json")["stages"]
    assert len([stage for stage in stages if stage["id"] >= 0]) == 65
    hydros = {
        hydro["name"]: hydro
        for hydro in _read_json(cut_months_case / "system" / "hydros.json")["hydros"]
    }
    boundary = _read_json(cut_months_case / "boundary_conditions.json")

    estrela, foz = hydros["ESTRELA"], hydros["FOZ DO PRATA"]
    assert estrela["entry_stage_id"] == 65
    assert estrela.get("filling") is None
    assert foz["entry_stage_id"] == 65
    assert foz["filling"]["start_stage_id"] == 62
    seeded = {seed["hydro_id"] for seed in boundary["hydros"] if "storage_hm3" in seed}
    assert {estrela["id"], foz["id"]} <= seeded


@requires_novomodelo_python
def test_cut_months_overlay_validates(cut_months_case: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    hydro_ids = {
        hydro["name"]: hydro["id"]
        for hydro in _read_json(cut_months_case / "system" / "hydros.json")["hydros"]
    }

    result = novomodelo.io.validate(str(cut_months_case))

    assert result["valid"] is True
    assert result["errors"] == []
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['FOZ DO PRATA']}"
    ]
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['ESTRELA']}"
    ]


def test_cut_months_overlay_geometry_covers_every_declared_storage_range(
    cut_months_case: Path,
) -> None:
    assert geometry_gaps(cut_months_case) == []


@pytest.fixture(scope="module")
def vazmaxt_case(converted: Callable[..., _StudyCase]) -> Path:
    return converted("vazmaxt").dst


def test_vazmaxt_overlay_writes_the_stage_maximum_outflow(vazmaxt_case: Path) -> None:
    hydro_ids = {
        hydro["name"]: hydro["id"]
        for hydro in _read_json(vazmaxt_case / "system" / "hydros.json")["hydros"]
    }
    stage_ids = {
        stage["start_date"][:7]: stage["id"]
        for stage in _read_json(vazmaxt_case / "stages.json")["stages"]
        if stage["id"] >= 0
    }
    rows = _read_rows(vazmaxt_case, "constraints/hydro_bounds.parquet")
    capped = hydro_ids["SERRA FACAO"]

    first, second = stage_ids["2027-01"], stage_ids["2027-07"]
    assert {
        row["stage_id"]: row["max_outflow_m3s"]
        for row in rows
        if row["hydro_id"] == capped
    } == {
        stage_id: None if stage_id < first else 300.0 if stage_id < second else 200.0
        for stage_id in stage_ids.values()
    }
    assert {row["max_outflow_m3s"] for row in rows if row["hydro_id"] != capped} == {
        None
    }


@requires_novomodelo_python
def test_vazmaxt_overlay_case_validates(vazmaxt_case: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    result = novomodelo.io.validate(str(vazmaxt_case))

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.fixture(scope="module")
def rhq_case(converted: Callable[..., _StudyCase]) -> Path:
    return converted("rhq").dst


def test_rhq_overlay_writes_the_flow_constraint_with_its_bounds(
    rhq_case: Path,
) -> None:
    constraints = _read_json(rhq_case / "constraints" / "generic_constraints.json")[
        "constraints"
    ]

    assert [constraint["id"] for constraint in constraints] == list(
        range(len(constraints))
    )
    assert constraints[-1]["name"] == "RHQ_1"
    assert {
        row["constraint_id"]
        for row in _read_rows(rhq_case, "constraints/generic_constraint_bounds.parquet")
    } == set(range(len(constraints)))


@requires_novomodelo_python
def test_rhq_overlay_case_validates(rhq_case: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    result = novomodelo.io.validate(str(rhq_case))

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.fixture(scope="module")
def micropenalties_case(converted: Callable[..., _StudyCase]) -> Path:
    return converted("micropenalties").dst


def test_micropenalties_overlay_writes_the_file_values(
    micropenalties_case: Path, converted: Callable[..., _StudyCase]
) -> None:
    mini = _read_json(converted("mini").dst / "penalties.json")
    penalties = _read_json(micropenalties_case / "penalties.json")

    assert penalties["line"]["exchange_cost"] == pytest.approx(0.000280)
    assert penalties["bus"]["excess_cost"] == pytest.approx(0.000360)
    assert penalties["hydro"]["diversion_cost"] == 0.0
    assert penalties["hydro"]["spillage_cost"] == pytest.approx(
        mini["hydro"]["spillage_cost"] * 0.000310 / 0.000300
    )
    assert penalties["hydro"]["turbined_cost"] == pytest.approx(
        mini["hydro"]["turbined_cost"] * 0.000340 / 0.000333
    )
    assert (
        penalties["non_controllable_source"]["curtailment_cost"]
        == mini["non_controllable_source"]["curtailment_cost"]
    )

    lines = _read_json(micropenalties_case / "system" / "lines.json")["lines"]
    fictitious = [line["exchange_cost"] for line in lines if "exchange_cost" in line]
    assert fictitious
    assert fictitious == pytest.approx([0.000140] * len(fictitious))

    overrides = micropenalties_case / "constraints" / "penalty_overrides_hydro.parquet"
    if overrides.exists():
        assert set(pq.read_table(overrides)["diversion_cost"].to_pylist()) == {0.0}


@requires_novomodelo_python
def test_micropenalties_overlay_case_validates(micropenalties_case: Path) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    result = novomodelo.io.validate(str(micropenalties_case))

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.mark.parametrize(
    ("study_months", "post_study_months"),
    [(None, POST_STUDY_STAGES), (DECK_STUDY_MONTHS, POST_STUDY_STAGES)],
    ids=["q-deck", "both-deck"],
)
def test_post_study_months_at_the_decks_value_matches_the_default(
    converted: Callable[..., _StudyCase],
    study_months: int | None,
    post_study_months: int,
) -> None:
    default = converted("mini")
    at_deck_value = converted("mini", study_months, post_study_months)

    files = _case_files(default.dst)
    assert files == _case_files(at_deck_value.dst)
    for rel in files:
        _assert_same_file(default.dst / rel, at_deck_value.dst / rel, rel)
    assert _diagnostic_triples(at_deck_value.report) == _diagnostic_triples(
        default.report
    )


@pytest.mark.parametrize("post_study_months", [0, 24, 120])
def test_post_study_months_matches_a_deck_with_that_value(
    converted: Callable[..., _StudyCase], post_study_months: int
) -> None:
    option = converted("mini", None, post_study_months)
    copy = converted(f"copy-{post_study_months // 12}")

    files = _case_files(option.dst)
    assert files == _case_files(copy.dst)
    for rel in files:
        if rel.as_posix() not in POST_STUDY_ORACLE_ALLOWLIST:
            _assert_same_file(option.dst / rel, copy.dst / rel, rel)
    triples = _diagnostic_triples(option.report)
    changed = [
        triple for triple in triples if triple[0] == "study-horizon-post-study-changed"
    ]
    assert len(changed) == 1
    triples.remove(changed[0])
    assert triples == _diagnostic_triples(copy.report)


@pytest.mark.parametrize("case", POST_STUDY_STAGE_COUNTS)
def test_post_study_months_sets_the_stage_count(
    converted: Callable[..., _StudyCase], case: str
) -> None:
    study_months, post_study_months, expected = POST_STUDY_STAGE_COUNTS[case]
    result = converted("mini", study_months, post_study_months)

    stages = _read_json(result.dst / "stages.json")["stages"]
    assert len([stage for stage in stages if stage["id"] >= 0]) == expected
    assert result.report.stage_count == expected


@pytest.mark.parametrize("post_study_months", [12, 18], ids=["whole-year", "part-year"])
def test_cut_months_keep_the_entity_ids(
    converted: Callable[..., _StudyCase], post_study_months: int
) -> None:
    at_deck_value = converted("cut-months")
    cut = converted("cut-months", None, post_study_months)

    for entity in ("hydros", "thermals", "lines", "non_controllable_sources"):
        deck_ids = _entity_ids(at_deck_value.dst, entity)
        assert deck_ids
        assert _entity_ids(cut.dst, entity) == deck_ids, entity


def test_added_part_year_repeats_the_post_study_month_by_month(
    converted: Callable[..., _StudyCase],
) -> None:
    horizon = _horizon(None, 66)
    means = _load_means(converted("mini", None, 66).dst)
    buses = {bus for bus, _ in means}

    for stage in range(horizon.deck_total_stages, horizon.total_stages):
        source = horizon.cutoff_source_stage(stage)
        assert source == stage - 12
        for bus in buses:
            assert means[bus, stage] == means[bus, source]


@requires_novomodelo_python
@pytest.mark.parametrize("case", POST_STUDY_STAGE_COUNTS)
def test_post_study_months_mini_deck_validates(
    converted: Callable[..., _StudyCase], case: str
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    study_months, post_study_months, _ = POST_STUDY_STAGE_COUNTS[case]

    result = novomodelo.io.validate(
        str(converted("mini", study_months, post_study_months).dst)
    )
    assert result["valid"] is True
    assert result["errors"] == []
