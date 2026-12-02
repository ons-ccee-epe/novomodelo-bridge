"""End-to-end schema-load gate for the NEWAVE conversion track.

Tier-2 (needs the ``novomodelo-python`` wheel, no solver binary): runs the real
``convert_newave_case`` against the committed ``tests/decks/newave_mini/``
deck and then the real ``novomodelo.io.validate`` on the produced case, so a
schema-shape regression that makes converted output unloadable fails CI
instead of passing silently.

The ``study_months`` tests convert the same deck once per study length and pin
what a shortened study repeats, freezes and keeps against the default case.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from inewave.newave import Dger

from novomodelo_bridge.core.conversion import ConversionReport
from novomodelo_bridge.newave.horizon import StudyHorizon, study_horizon
from novomodelo_bridge.newave.pipeline import convert_newave_case
from tests.conftest import (
    FloatDigitsKwargs,
    case_json_floats,
    requires_novomodelo_python,
    write_cut_months_overlay,
    write_dormant_overlay,
)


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

    # Pins the CaseWriter Option-A byte format (a single trailing newline),
    # the one on-disk change from routing NEWAVE writes through the writer.
    assert (dst / "config.json").read_text(encoding="utf-8").endswith("\n")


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


MINI_DECK = Path(__file__).parents[1] / "decks" / "newave_mini"
DECK_STUDY_MONTHS = 53
POST_STUDY_STAGES = 60
MANIFEST = "conversion_manifest.json"

# A (file, field) pair joins this map only when a quantity the shortened study
# derives itself explains the difference below the transition (the mean load
# behind the deficit depth, the stage transitions, the anticipated-dispatch
# truncation, the shist.dat range); its value names that quantity. Any other
# difference is a freeze or a window leaking into the study.
STUDY_PREFIX_ALLOWLIST: Mapping[tuple[str, str], str] = {}


class _StudyCase(NamedTuple):
    dst: Path
    report: ConversionReport


@pytest.fixture(scope="module")
def study_months_cases(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int | None, _StudyCase]:
    cases: dict[int | None, _StudyCase] = {}
    for study_months in (None, DECK_STUDY_MONTHS, 36, 12):
        dst = tmp_path_factory.mktemp(f"study_months_{study_months}")
        cases[study_months] = _StudyCase(
            dst, convert_newave_case(MINI_DECK, dst, study_months=study_months)
        )
    return cases


def _horizon(study_months: int) -> StudyHorizon:
    dger = Dger.read(str(MINI_DECK / "dger.dat"))
    return study_horizon(dger, study_months=study_months)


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
    rows = pq.read_table(dst / "constraints" / "line_bounds.parquet").to_pylist()
    return {
        row["stage_id"]: row["direct_mw"]
        for row in rows
        if row["line_id"] == line_id and row["block_id"] is None
    }


def _load_means(dst: Path) -> dict[tuple[int, int], float]:
    rows = pq.read_table(dst / "scenarios" / "load_seasonal_stats.parquet").to_pylist()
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
        below = table.filter(pc.less(table["stage_id"], study_months))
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
    [filling] = [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['FOZ DO PRATA']}"
    ]
    assert "never operates within this study" in filling["message"]
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['ESTRELA']}"
    ]


@pytest.fixture(scope="module")
def cut_months_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cut_months")
    dst = root / "case"
    convert_newave_case(
        write_cut_months_overlay(root / "deck"), dst, post_study_months=12
    )
    return dst


def test_cut_months_overlay_writes_the_never_operating_encodings(
    cut_months_case: Path,
) -> None:
    stages = _read_json(cut_months_case / "stages.json")["stages"]
    assert len([stage for stage in stages if stage["id"] >= 0]) == 65
    hydros = {
        hydro["name"]: hydro
        for hydro in _read_json(cut_months_case / "system" / "hydros.json")["hydros"]
    }
    initial = _read_json(cut_months_case / "initial_conditions.json")

    estrela, foz = hydros["ESTRELA"], hydros["FOZ DO PRATA"]
    assert estrela["entry_stage_id"] == 65
    assert estrela.get("filling") is None
    assert foz["entry_stage_id"] == 65
    assert foz["filling"]["start_stage_id"] == 62
    assert estrela["id"] in {seed["hydro_id"] for seed in initial["storage"]}
    assert [seed["hydro_id"] for seed in initial["filling_storage"]] == [foz["id"]]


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
    [filling] = [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['FOZ DO PRATA']}"
    ]
    assert "never operates within this study" in filling["message"]
    assert not [
        warning
        for warning in result["warnings"]
        if warning["entity"] == f"Hydro {hydro_ids['ESTRELA']}"
    ]
