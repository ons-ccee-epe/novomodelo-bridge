"""A converted case identifies each plant, bus and pumping station by its deck
code.

Converts ``tests/decks/decomp_mini/`` and variants of it that drop plants, put
one back between two codes the deck keeps, have a plant come into or go out
of service on a stage inside the horizon, or recode and drop pumping stations,
and checks that no other entity changes id, name or data. A variant that
declares one code twice is refused.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.preflight import PreflightVerdict
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.pipeline import convert_decomp_case
from novomodelo_bridge.decomp.preflight import run_decomp_preflight
from tests._case_ids import (
    assert_tables_agree_on,
    entities,
    entries_by_id,
    names_by_id,
    rows_by_stage,
    stage_count,
    stages_that_differ,
)

_DECK = Path(__file__).parents[1] / "decks" / "decomp_mini"
_DADGER = "dadger.rv2"

#: Records led by the code of the plant they describe.
_HYDRO_RECORDS = ("UH", "TI", "MP", "FD", "VE", "AC")
#: Records naming a hydro elsewhere on the line: a plant one of them names stays.
_HYDRO_REFERENCES = ("FU", "CQ", "CV", "VI", "EZ", "UE", "VL", "VU", "VA", "CX")
_THERMAL_REFERENCES = ("FT",)

#: Has an ``MP`` record; out of service on the stages the record gives factor 0.
_MAINTAINED_HYDRO = 1
#: Has an ``AC NUMMAQ`` record that leaves one machine of its set 1 out.
_EXPANDED_HYDRO = 12
#: Marked ``NW`` in ``UH``: in the case, entering after the last stage.
_DORMANT_HYDRO = 260
#: Each has one ``CT`` record, for stage 1, with capacity on every block.
_ENTERING_THERMAL = 12
_LEAVING_THERMAL = 13
#: The ``AC`` date of each 0-based stage a change is dated on.
_AC_DATE = {1: "MAR  2 2026", 2: "MAR  3 2026"}
_UNIT_GROUP_BOUNDS = "constraints/hydro_unit_group_bounds.parquet"
_THERMAL_BOUNDS = "constraints/thermal_bounds.parquet"


def _dadger_lines(deck: Path) -> list[str]:
    return (deck / _DADGER).read_text(encoding="latin-1").splitlines(keepends=True)


def _leading_code(line: str) -> int:
    return int(line[2:9].split()[0])


def _referenced(records: tuple[str, ...]) -> set[int]:
    """Every number on the lines of *records*, a superset of the plants named."""
    return {
        int(token)
        for line in _dadger_lines(_DECK)
        if line[:2] in records
        for token in line[2:].split()
        if token.isdigit()
    }


def _deck_without(dst: Path, *, hydros: set[int], thermals: set[int]) -> Path:
    shutil.copytree(_DECK, dst)
    kept = [
        line
        for line in _dadger_lines(_DECK)
        if not (
            (line[:2] in _HYDRO_RECORDS and _leading_code(line) in hydros)
            or (line[:2] == "CT" and _leading_code(line) in thermals)
        )
    ]
    (dst / _DADGER).write_text("".join(kept), encoding="latin-1")
    return dst


def _droppable_hydros(case_dir: Path) -> list[int]:
    """The converted headwaters no other record of the deck names."""
    hydros = entities(case_dir, "hydros")
    fed = {hydro["downstream_id"] for hydro in hydros}
    fed |= {
        hydro["diversion"]["downstream_id"]
        for hydro in hydros
        if hydro.get("diversion")
    }
    named = _referenced(_HYDRO_REFERENCES)
    return sorted(
        hydro["id"]
        for hydro in hydros
        if hydro["id"] not in fed and hydro["id"] not in named
    )


def _cascade_of(case_dir: Path, code: int) -> set[int]:
    """Every plant sharing a cascade with *code*, itself included."""
    neighbours: dict[int, set[int]] = {
        hydro["id"]: set() for hydro in entities(case_dir, "hydros")
    }
    for hydro in entities(case_dir, "hydros"):
        targets = [hydro["downstream_id"]]
        if hydro.get("diversion"):
            targets.append(hydro["diversion"]["downstream_id"])
        for target in targets:
            if target in neighbours:
                neighbours[hydro["id"]].add(target)
                neighbours[target].add(hydro["id"])
    seen = {code}
    frontier = [code]
    while frontier:
        for neighbour in neighbours[frontier.pop()] - seen:
            seen.add(neighbour)
            frontier.append(neighbour)
    return seen


def _spread(codes: list[int]) -> set[int]:
    """A low, a middle and a high code."""
    return {codes[0], codes[len(codes) // 2], codes[-1]}


@pytest.fixture(scope="module")
def base_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    case_dir = tmp_path_factory.mktemp("base") / "case"
    convert_decomp_case(_DECK, case_dir)
    return case_dir


@pytest.fixture(scope="module")
def dropped(base_case: Path) -> dict[str, set[int]]:
    named = _referenced(_THERMAL_REFERENCES)
    thermals = [
        code for code in names_by_id(base_case, "thermals") if code not in named
    ]
    return {
        "hydros": _spread(_droppable_hydros(base_case)),
        "thermals": _spread(sorted(thermals)),
    }


@pytest.fixture(scope="module")
def reduced_case(
    tmp_path_factory: pytest.TempPathFactory, dropped: dict[str, set[int]]
) -> Path:
    root = tmp_path_factory.mktemp("reduced")
    deck = _deck_without(
        root / "deck", hydros=dropped["hydros"], thermals=dropped["thermals"]
    )
    convert_decomp_case(deck, root / "case")
    return root / "case"


@pytest.fixture(scope="module")
def refilled_case(
    tmp_path_factory: pytest.TempPathFactory, dropped: dict[str, set[int]]
) -> Path:
    """The reduced deck with its middle hydro and thermal put back."""
    root = tmp_path_factory.mktemp("refilled")
    deck = _deck_without(
        root / "deck",
        hydros=dropped["hydros"] - {sorted(dropped["hydros"])[1]},
        thermals=dropped["thermals"] - {sorted(dropped["thermals"])[1]},
    )
    convert_decomp_case(deck, root / "case")
    return root / "case"


def test_every_hydro_id_is_the_uh_code_of_the_plant_it_names(base_case: Path) -> None:
    hidr = DecompCase.from_directory(_DECK).hidr

    for hydro_id, name in names_by_id(base_case, "hydros").items():
        assert str(hidr.loc[hydro_id, "nome_usina"]).strip() == name


def test_every_thermal_id_is_the_ct_code_of_the_plant_it_names(base_case: Path) -> None:
    deck_names = {
        _leading_code(line): line[14:24].strip()
        for line in _dadger_lines(_DECK)
        if line[:2] == "CT"
    }

    for thermal_id, name in names_by_id(base_case, "thermals").items():
        assert deck_names.get(thermal_id) == name


def test_every_bus_id_is_its_sb_code_and_the_transhipment_bus_keeps_its_own(
    base_case: Path,
) -> None:
    assert names_by_id(base_case, "buses") == {
        1: "SE",
        2: "S",
        3: "NE",
        4: "N",
        11: "FC",
        6: "IV",
    }


@pytest.mark.parametrize("kind", ["hydros", "thermals"])
def test_dropping_plants_moves_no_other_plant(
    base_case: Path, reduced_case: Path, dropped: dict[str, set[int]], kind: str
) -> None:
    before = names_by_id(base_case, kind)
    after = names_by_id(reduced_case, kind)

    assert dropped[kind] <= before.keys()
    assert after == {
        entity_id: name
        for entity_id, name in before.items()
        if entity_id not in dropped[kind]
    }


@pytest.mark.parametrize("kind", ["hydros", "thermals"])
def test_adding_a_plant_between_two_codes_moves_no_other_plant(
    reduced_case: Path, refilled_case: Path, dropped: dict[str, set[int]], kind: str
) -> None:
    added = sorted(dropped[kind])[1]
    before = names_by_id(reduced_case, kind)
    after = names_by_id(refilled_case, kind)

    assert min(before) < added < max(before)
    assert added not in before
    assert after.keys() == before.keys() | {added}
    assert all(after[entity_id] == name for entity_id, name in before.items())


def test_dropping_plants_leaves_the_data_of_the_other_cascades_as_it_was(
    base_case: Path, reduced_case: Path, dropped: dict[str, set[int]]
) -> None:
    touched = set().union(*(_cascade_of(base_case, code) for code in dropped["hydros"]))
    untouched = sorted(set(names_by_id(reduced_case, "hydros")) - touched)
    assert untouched

    assert entries_by_id(reduced_case, "hydros", untouched) == entries_by_id(
        base_case, "hydros", untouched
    )
    assert_tables_agree_on(base_case, reduced_case, "hydro_id", untouched)


def test_dropping_thermals_leaves_the_bounds_of_the_others_as_they_were(
    base_case: Path, reduced_case: Path
) -> None:
    kept = sorted(names_by_id(reduced_case, "thermals"))

    assert_tables_agree_on(base_case, reduced_case, "thermal_id", kept)


def _ct_record(first: str, *, stage: int, capacity: bool) -> str:
    """The ``CT`` record *first* for the 0-based *stage*, with its inflexibility
    and availability on every block, or with both at zero."""
    blocks = first.rstrip("\n")[29:]
    if not capacity:
        # CT gives each block 20 columns: inflexibility, availability, cost.
        blocks = "".join(
            "  0.0  0.0" + blocks[start + 10 : start + 20]
            for start in range(0, len(blocks), 20)
        )
    return f"{first[:24]}{stage + 1:2d}   {blocks}\n"


def _changed_from(stage: int, line: str, n_stages: int) -> list[str]:
    """The records that replace *line* so that each plant of the module changes
    state on the 0-based *stage*; a stage past the last one changes nothing
    inside the horizon."""
    record = line[:2]
    code = _leading_code(line) if record in ("MP", "CT", "AC") else None
    inside = stage < n_stages
    if record == "MP" and code == _MAINTAINED_HYDRO:
        factors = "".join("0.000" if s < stage else "1.000" for s in range(n_stages))
        return [f"MP  {code:3d}  {factors}\n"]
    if record == "CT" and code == _ENTERING_THERMAL:
        entering = [_ct_record(line, stage=stage, capacity=True)] if inside else []
        return [_ct_record(line, stage=0, capacity=False), *entering]
    if record == "CT" and code == _LEAVING_THERMAL:
        leaving = [_ct_record(line, stage=stage, capacity=False)] if inside else []
        return [line, *leaving]
    if record == "AC" and code == _EXPANDED_HYDRO and "NUMMAQ" in line and inside:
        date_column = line.index("MAR")
        back = line[:date_column].replace("1    3", "1    4") + _AC_DATE[stage]
        return [line, back + "\n"]
    return [line]


def _deck_changing_on(dst: Path, stage: int, n_stages: int) -> Path:
    shutil.copytree(_DECK, dst)
    lines = [
        new
        for line in _dadger_lines(_DECK)
        for new in _changed_from(stage, line, n_stages)
    ]
    (dst / _DADGER).write_text("".join(lines), encoding="latin-1")
    return dst


_MID_HORIZON = 2
_A_STAGE_EARLIER = 1


@pytest.fixture(scope="module")
def staged_cases(
    tmp_path_factory: pytest.TempPathFactory, base_case: Path
) -> dict[int, Path]:
    """The case of the deck changing on each stage, keyed by that stage; the
    stage count is the key of the deck whose plants never change."""
    n_stages = stage_count(base_case)
    cases: dict[int, Path] = {}
    for stage in (_MID_HORIZON, _A_STAGE_EARLIER, n_stages):
        root = tmp_path_factory.mktemp(f"changing_on_{stage}")
        deck = _deck_changing_on(root / "deck", stage, n_stages)
        convert_decomp_case(deck, root / "case")
        cases[stage] = root / "case"
    return cases


@pytest.fixture(scope="module")
def without_dormant_mark_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The deck whose dormant plant loses its ``NW`` mark, which leaves it with
    neither a mark nor an initial volume."""
    root = tmp_path_factory.mktemp("unmarked")
    shutil.copytree(_DECK, root / "deck")
    lines = [
        line.replace("NW", "  ")
        if line[:2] == "UH" and _leading_code(line) == _DORMANT_HYDRO
        else line
        for line in _dadger_lines(_DECK)
    ]
    (root / "deck" / _DADGER).write_text("".join(lines), encoding="latin-1")
    convert_decomp_case(root / "deck", root / "case")
    return root / "case"


def _stages_with(case_dir: Path, table: str, id_column: str, entity: int) -> set[int]:
    """The stages where *entity* may generate."""
    return {
        stage_id
        for stage_id, rows in rows_by_stage(case_dir, table, id_column, entity).items()
        if any((row["max_generation_mw"] or 0.0) > 0.0 for row in rows)
    }


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER])
def test_a_hydro_out_of_service_until_mid_horizon_keeps_its_uh_code_on_every_stage(
    staged_cases: dict[int, Path], stage: int
) -> None:
    case_dir = staged_cases[stage]
    n_stages = stage_count(case_dir)

    bounds = rows_by_stage(case_dir, _UNIT_GROUP_BOUNDS, "hydro_id", _MAINTAINED_HYDRO)

    assert 0 < stage < n_stages
    assert bounds.keys() == set(range(n_stages))
    assert _stages_with(
        case_dir, _UNIT_GROUP_BOUNDS, "hydro_id", _MAINTAINED_HYDRO
    ) == set(range(stage, n_stages))


def test_a_hydro_out_of_service_on_every_stage_keeps_its_uh_code(
    staged_cases: dict[int, Path], base_case: Path
) -> None:
    case_dir = staged_cases[stage_count(base_case)]

    assert (
        names_by_id(case_dir, "hydros")[_MAINTAINED_HYDRO]
        == names_by_id(base_case, "hydros")[_MAINTAINED_HYDRO]
    )
    assert not _stages_with(case_dir, _UNIT_GROUP_BOUNDS, "hydro_id", _MAINTAINED_HYDRO)


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER])
def test_a_machine_that_enters_mid_horizon_changes_its_plant_from_that_stage_on(
    base_case: Path, staged_cases: dict[int, Path], stage: int
) -> None:
    assert stages_that_differ(
        base_case, staged_cases[stage], _UNIT_GROUP_BOUNDS, "hydro_id", _EXPANDED_HYDRO
    ) == set(range(stage, stage_count(base_case)))


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER])
def test_a_thermal_that_enters_mid_horizon_has_capacity_from_its_entry_stage_on(
    staged_cases: dict[int, Path], stage: int
) -> None:
    case_dir = staged_cases[stage]

    assert _stages_with(
        case_dir, _THERMAL_BOUNDS, "thermal_id", _ENTERING_THERMAL
    ) == set(range(stage, stage_count(case_dir)))


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER])
def test_a_thermal_that_leaves_mid_horizon_has_capacity_up_to_its_last_stage(
    staged_cases: dict[int, Path], stage: int
) -> None:
    assert _stages_with(
        staged_cases[stage], _THERMAL_BOUNDS, "thermal_id", _LEAVING_THERMAL
    ) == set(range(stage))


def test_a_thermal_that_never_enters_keeps_its_ct_code_and_has_no_capacity(
    staged_cases: dict[int, Path], base_case: Path
) -> None:
    case_dir = staged_cases[stage_count(base_case)]

    bounds = rows_by_stage(case_dir, _THERMAL_BOUNDS, "thermal_id", _ENTERING_THERMAL)

    assert (
        names_by_id(case_dir, "thermals")[_ENTERING_THERMAL]
        == names_by_id(base_case, "thermals")[_ENTERING_THERMAL]
    )
    assert bounds.keys() == set(range(stage_count(case_dir)))
    assert not _stages_with(case_dir, _THERMAL_BOUNDS, "thermal_id", _ENTERING_THERMAL)


def test_plants_in_service_from_the_first_stage_have_capacity_on_every_stage(
    base_case: Path,
) -> None:
    every_stage = set(range(stage_count(base_case)))

    assert (
        _stages_with(base_case, _UNIT_GROUP_BOUNDS, "hydro_id", _MAINTAINED_HYDRO)
        == every_stage
    )
    for thermal in (_ENTERING_THERMAL, _LEAVING_THERMAL):
        assert (
            _stages_with(base_case, _THERMAL_BOUNDS, "thermal_id", thermal)
            == every_stage
        )


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER, None])
def test_plants_that_change_on_any_stage_move_no_other_plant(
    base_case: Path, staged_cases: dict[int, Path], stage: int | None
) -> None:
    case_dir = staged_cases[stage_count(base_case) if stage is None else stage]

    for kind in ("hydros", "thermals", "buses"):
        assert names_by_id(case_dir, kind) == names_by_id(base_case, kind)


@pytest.mark.parametrize("stage", [_MID_HORIZON, _A_STAGE_EARLIER, None])
def test_plants_that_change_on_any_stage_change_no_other_plant(
    base_case: Path, staged_cases: dict[int, Path], stage: int | None
) -> None:
    case_dir = staged_cases[stage_count(base_case) if stage is None else stage]
    hydros = sorted(
        names_by_id(base_case, "hydros").keys() - {_MAINTAINED_HYDRO, _EXPANDED_HYDRO}
    )
    thermals = sorted(
        names_by_id(base_case, "thermals").keys()
        - {_ENTERING_THERMAL, _LEAVING_THERMAL}
    )

    assert entries_by_id(case_dir, "hydros", hydros) == entries_by_id(
        base_case, "hydros", hydros
    )
    assert entries_by_id(case_dir, "thermals", thermals) == entries_by_id(
        base_case, "thermals", thermals
    )
    assert_tables_agree_on(base_case, case_dir, "hydro_id", hydros)
    assert_tables_agree_on(base_case, case_dir, "thermal_id", thermals)


@pytest.mark.parametrize(
    ("table", "id_column", "plant"),
    [
        (_UNIT_GROUP_BOUNDS, "hydro_id", _MAINTAINED_HYDRO),
        (_UNIT_GROUP_BOUNDS, "hydro_id", _EXPANDED_HYDRO),
        (_THERMAL_BOUNDS, "thermal_id", _ENTERING_THERMAL),
        (_THERMAL_BOUNDS, "thermal_id", _LEAVING_THERMAL),
    ],
)
def test_moving_the_stage_a_plant_changes_on_changes_its_bounds_between_the_two_stages_only(
    staged_cases: dict[int, Path], table: str, id_column: str, plant: int
) -> None:
    assert stages_that_differ(
        staged_cases[_A_STAGE_EARLIER],
        staged_cases[_MID_HORIZON],
        table,
        id_column,
        plant,
    ) == set(range(_A_STAGE_EARLIER, _MID_HORIZON))


def test_a_plant_that_enters_after_the_study_stays_under_its_uh_code_and_never_enters(
    base_case: Path,
) -> None:
    hidr = DecompCase.from_directory(_DECK).hidr
    (dormant,) = entries_by_id(base_case, "hydros", [_DORMANT_HYDRO]).values()

    assert dormant["name"] == str(hidr.loc[_DORMANT_HYDRO, "nome_usina"]).strip()
    assert dormant["entry_stage_id"] == stage_count(base_case)


def test_a_dormant_plant_left_out_of_the_case_moves_no_other_plant(
    base_case: Path, without_dormant_mark_case: Path
) -> None:
    before = names_by_id(base_case, "hydros")
    after = names_by_id(without_dormant_mark_case, "hydros")

    assert min(after) < _DORMANT_HYDRO < max(after)
    assert after == {
        hydro_id: name
        for hydro_id, name in before.items()
        if hydro_id != _DORMANT_HYDRO
    }


def test_a_dormant_plant_left_out_of_the_case_leaves_the_plants_it_does_not_drain_into_as_they_were(
    base_case: Path, without_dormant_mark_case: Path
) -> None:
    (dormant,) = entries_by_id(base_case, "hydros", [_DORMANT_HYDRO]).values()
    kept = sorted(names_by_id(without_dormant_mark_case, "hydros"))
    others = [hydro_id for hydro_id in kept if hydro_id != dormant["downstream_id"]]

    assert entries_by_id(without_dormant_mark_case, "hydros", kept) == entries_by_id(
        base_case, "hydros", kept
    )
    assert_tables_agree_on(base_case, without_dormant_mark_case, "hydro_id", others)


#: The deck's ``UE`` code to the variant's: out of order, with gaps, none at 0.
_RECODED_STATIONS = {1: 20, 2: 3, 3: 12, 4: 5}
#: No ``CQ`` record names it.
_UNNAMED_STATION = 5
#: An ``HQ`` constraint on the pumped flow of two stations, which stays a
#: generic constraint.
_TWO_STATION_CONSTRAINT = 990
_PUMPING_BOUNDS = "constraints/pumping_bounds.parquet"


def _recoded_station_line(line: str) -> str:
    """*line* with its ``UE`` code, or the station of its ``QBOM`` term, recoded."""
    if line[:2] == "UE":
        return f"{line[:4]}{_RECODED_STATIONS[int(line[4:7])]:03d}{line[7:]}"
    if line[:2] == "CQ" and "QBOM" in line:
        return f"{line[:14]}{_RECODED_STATIONS[int(line[14:17])]:3d}{line[17:]}"
    return line


def _two_station_constraint() -> list[str]:
    first, second = sorted(_RECODED_STATIONS.values())[1:3]
    return [
        f"HQ  {_TWO_STATION_CONSTRAINT}   1    4\n",
        f"LQ  {_TWO_STATION_CONSTRAINT}   1"
        "                 300.00              300.00              300.00\n",
        f"CQ  {_TWO_STATION_CONSTRAINT}   1   {first:3d}         1.0     QBOM\n",
        f"CQ  {_TWO_STATION_CONSTRAINT}   1   {second:3d}         1.0     QBOM\n",
    ]


def _deck_with_recoded_stations(dst: Path, *, without: int | None = None) -> Path:
    shutil.copytree(_DECK, dst)
    lines: list[str] = []
    for line in map(_recoded_station_line, _dadger_lines(_DECK)):
        if line[:2] == "UE" and int(line[4:7]) == without:
            continue
        if line[:2] == "HQ" and not any(kept[:2] == "HQ" for kept in lines):
            lines.extend(_two_station_constraint())
        lines.append(line)
    (dst / _DADGER).write_text("".join(lines), encoding="latin-1")
    return dst


@pytest.fixture(scope="module")
def recoded_stations_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("recoded_stations")
    convert_decomp_case(_deck_with_recoded_stations(root / "deck"), root / "case")
    return root / "case"


@pytest.fixture(scope="module")
def fewer_stations_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("fewer_stations")
    deck = _deck_with_recoded_stations(root / "deck", without=_UNNAMED_STATION)
    convert_decomp_case(deck, root / "case")
    return root / "case"


def _ue_names(deck_lines: list[str]) -> dict[int, str]:
    return {
        int(line[4:7]): line[14:26].strip() for line in deck_lines if line[:2] == "UE"
    }


def _without_id(entity: dict) -> dict:
    return {key: value for key, value in entity.items() if key != "id"}


def test_every_pumping_station_id_is_the_ue_code_of_the_station_it_names(
    base_case: Path,
) -> None:
    names = names_by_id(base_case, "pumping_stations")

    assert names == _ue_names(_dadger_lines(_DECK))
    assert 0 not in names


def test_recoded_pumping_stations_take_their_new_ue_codes(
    base_case: Path, recoded_stations_case: Path
) -> None:
    before = {s["id"]: s for s in entities(base_case, "pumping_stations")}
    after = {s["id"]: s for s in entities(recoded_stations_case, "pumping_stations")}

    assert after.keys() == set(_RECODED_STATIONS.values())
    for old, new in _RECODED_STATIONS.items():
        assert _without_id(after[new]) == _without_id(before[old])


def test_the_pumping_bounds_of_a_recoded_station_are_under_its_new_code(
    base_case: Path, recoded_stations_case: Path
) -> None:
    def _rows(case_dir: Path, station: int) -> dict[int, list[dict]]:
        return {
            stage: [
                {k: v for k, v in row.items() if k != "pumping_station_id"}
                for row in rows
            ]
            for stage, rows in rows_by_stage(
                case_dir, _PUMPING_BOUNDS, "pumping_station_id", station
            ).items()
        }

    bounded = [old for old in _RECODED_STATIONS if _rows(base_case, old)]
    assert bounded
    for old in bounded:
        assert _rows(recoded_stations_case, _RECODED_STATIONS[old]) == _rows(
            base_case, old
        )
    for old in set(_RECODED_STATIONS) - set(_RECODED_STATIONS.values()):
        assert not _rows(recoded_stations_case, old)


def test_a_generic_constraint_names_each_pumping_station_by_its_ue_code(
    recoded_stations_case: Path,
) -> None:
    document = json.loads(
        (recoded_stations_case / "constraints" / "generic_constraints.json").read_text(
            "utf-8"
        )
    )
    first, second = sorted(_RECODED_STATIONS.values())[1:3]

    named = {
        int(station)
        for constraint in document["constraints"]
        for station in re.findall(r"pumping_flow\((\d+)\)", constraint["expression"])
    }

    assert named == {first, second}


def test_dropping_a_pumping_station_moves_and_changes_no_other_station(
    recoded_stations_case: Path, fewer_stations_case: Path
) -> None:
    kept = sorted(set(_RECODED_STATIONS.values()) - {_UNNAMED_STATION})

    assert names_by_id(fewer_stations_case, "pumping_stations").keys() == set(kept)
    assert entries_by_id(
        fewer_stations_case, "pumping_stations", kept
    ) == entries_by_id(recoded_stations_case, "pumping_stations", kept)
    assert_tables_agree_on(
        recoded_stations_case, fewer_stations_case, "pumping_station_id", kept
    )


def _first_line(record: str, *, of: int | None = None) -> str:
    return next(
        line
        for line in _dadger_lines(_DECK)
        if line[:2] == record and (of is None or _leading_code(line) == of)
    )


def _in_another_subsystem(ct_line: str) -> str:
    return f"{ct_line[:9]}{int(ct_line[9:11]) + 1:2d}{ct_line[11:]}"


def _on_stage(ct_line: str, stage: int) -> str:
    return f"{ct_line[:24]}{stage:2d}{ct_line[26:]}"


_SPARSE_THERMAL = 1

_REPEATS = {
    "UH": lambda: [_first_line("UH")],
    "SB": lambda: [_first_line("SB")],
    "UE": lambda: [_first_line("UE")],
    "CT-subsystem": lambda: [
        _on_stage(_in_another_subsystem(_first_line("CT", of=_SPARSE_THERMAL)), 2)
    ],
    "CT-stage": lambda: [_first_line("CT", of=_SPARSE_THERMAL)],
}
_REPEAT_MESSAGES = {
    "UH": r"hydro plant codes \[\d+\] more than once in UH codigo_usina",
    "SB": r"subsystem codes \[1\] more than once in SB codigo_submercado",
    "UE": r"pumping station codes \[1\] more than once in UE codigo_usina",
    "CT-subsystem": r"thermal plant codes \[1\] under more than one subsystem in CT",
    "CT-stage": r"thermal plant codes \[1\] more than once for one stage in CT",
}


def _deck_repeating(dst: Path, kind: str) -> Path:
    """The deck with one more record of *kind*, placed after the record's last."""
    shutil.copytree(_DECK, dst)
    record = kind[:2]
    lines = _dadger_lines(_DECK)
    last = max(index for index, line in enumerate(lines) if line[:2] == record)
    lines[last + 1 : last + 1] = _REPEATS[kind]()
    (dst / _DADGER).write_text("".join(lines), encoding="latin-1")
    return dst


def test_the_deck_declares_a_thermal_on_several_stages(base_case: Path) -> None:
    stages = [
        line[24:26]
        for line in _dadger_lines(_DECK)
        if line[:2] == "CT" and _leading_code(line) == _SPARSE_THERMAL
    ]

    assert len(stages) > 1
    assert len(set(stages)) == len(stages)
    assert _SPARSE_THERMAL in names_by_id(base_case, "thermals")


@pytest.mark.parametrize("kind", sorted(_REPEATS))
def test_a_deck_that_repeats_a_code_is_refused_naming_the_record_and_the_code(
    tmp_path: Path, kind: str
) -> None:
    deck = _deck_repeating(tmp_path / "deck", kind)

    with pytest.raises(FieldParseError, match=_REPEAT_MESSAGES[kind]) as raised:
        convert_decomp_case(deck, tmp_path / "case")

    assert raised.value.path == "dadger.rvN"
    assert not (tmp_path / "case" / "system").exists()


@pytest.mark.parametrize("kind", sorted(_REPEATS))
def test_the_check_reports_a_repeated_code_as_the_conversion_does(
    tmp_path: Path, kind: str
) -> None:
    result = run_decomp_preflight(_deck_repeating(tmp_path / "deck", kind))

    assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
    (diagnostic,) = [d for d in result.diagnostics if d.code == "source-field-parse"]
    assert re.search(_REPEAT_MESSAGES[kind], diagnostic.summary)
    assert "file: dadger.rvN" in diagnostic.notes
