"""A converted case identifies each plant and bus by its deck code.

Converts ``tests/decks/newave_mini/`` and variants of it that drop plants or
date a plant's entry into or exit from service inside the horizon, and checks
that no other plant changes id, name or data. A variant that declares one code
twice is refused. Each converted case starts from ``_shorter_history_copy`` of the
deck, whose shorter inflow history makes each conversion cheaper.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.core.preflight import PreflightVerdict
from novomodelo_bridge.newave.pipeline import convert_newave_case
from novomodelo_bridge.newave.preflight import run_preflight
from tests._case_ids import (
    assert_tables_agree_on,
    entities,
    entries_by_id,
    names_by_id,
    rows_by_stage,
    stage_count,
    stage_starting,
    stages_that_differ,
)
from tests.conftest import write_flag

_DECK = Path(__file__).parents[1] / "decks" / "newave_mini"
_HEADER_LINES = 2
#: The first year of the mini deck's inflow history, in ``dger.dat`` and in the
#: INIC.HIST column of every ``confhd.dat`` row.
_HISTORY_START = 1931
_SHORTER_HISTORY_START = 2011
#: One month of ``vazoes.dat``: 320 postos of 4 bytes each.
_VAZOES_RECORD_BYTES = 1280

#: ``NE`` in ``confhd.dat``: in the case only when ``exph.dat`` has it filling.
_FILLING_HYDRO = 260
_FILLING_MONTHS = 4
#: ``NE`` and ``EE`` in ``conft.dat``: each has capacity only inside a ``POTEF``
#: window of ``expt.dat``.
_ENTERING_THERMAL = 491
_LEAVING_THERMAL = 1
_BEFORE_THE_STUDY = (2026, 1)
_HYDRO_BOUNDS = "constraints/hydro_bounds.parquet"
_THERMAL_BOUNDS = "constraints/thermal_bounds.parquet"
#: One set of values per stage for every hydro, scaled by ``PROD_MEDIA_SIN``,
#: which counts an entering hydro from its first machine's stage on.
_SIN_PENALTIES = "constraints/penalty_overrides_hydro.parquet"

type _Month = tuple[int, int]


def _plant_rows(path: Path) -> dict[int, str]:
    """Plant code to its fixed-width row, for a file led by the plant code."""
    rows: dict[int, str] = {}
    for line in path.read_text(encoding="latin-1").splitlines()[_HEADER_LINES:]:
        code = line[:5].strip()
        if code.isdigit() and int(code) != 9999:
            rows[int(code)] = line
    return rows


def _confhd_names(deck: Path) -> dict[int, str]:
    return {
        code: row[6:18].strip()
        for code, row in _plant_rows(deck / "confhd.dat").items()
    }


def _confhd_downstream(deck: Path) -> dict[int, int]:
    return {
        code: int(row[25:29]) for code, row in _plant_rows(deck / "confhd.dat").items()
    }


def _conft_names(deck: Path) -> dict[int, str]:
    return {
        code: row[6:18].strip() for code, row in _plant_rows(deck / "conft.dat").items()
    }


def _without_rows(path: Path, codes: set[int]) -> None:
    lines = path.read_text(encoding="latin-1").splitlines(keepends=True)
    kept = [
        line
        for index, line in enumerate(lines)
        if index < _HEADER_LINES
        or not line[:5].strip().isdigit()
        or int(line[:5]) not in codes
    ]
    path.write_text("".join(kept), encoding="latin-1")


def _deck_without(
    src: Path, dst: Path, *, hydros: set[int], thermals: set[int]
) -> Path:
    shutil.copytree(src, dst)
    _without_rows(dst / "confhd.dat", hydros)
    for name in ("conft.dat", "clast.dat", "term.dat"):
        _without_rows(dst / name, thermals)
    return dst


def _confhd_postos(deck: Path) -> dict[int, int]:
    return {
        code: int(row[19:23]) for code, row in _plant_rows(deck / "confhd.dat").items()
    }


def _headwaters(case_dir: Path) -> list[int]:
    """The converted plants no other plant discharges into or shares a posto with.

    A plant sharing its posto may have a fictitious twin, which the conversion
    leaves out only while the plant is in the deck.
    """
    fed = set(_confhd_downstream(_DECK).values())
    postos = _confhd_postos(_DECK)
    shared = {
        posto for posto in postos.values() if list(postos.values()).count(posto) > 1
    }
    converted = {hydro["id"] for hydro in entities(case_dir, "hydros")}
    return sorted(
        code for code in converted if code not in fed and postos[code] not in shared
    )


def _cascade_of(code: int) -> set[int]:
    """Every plant sharing a cascade with *code*, itself included."""
    downstream = _confhd_downstream(_DECK)
    neighbours: dict[int, set[int]] = {plant: set() for plant in downstream}
    for plant, target in downstream.items():
        if target in neighbours:
            neighbours[plant].add(target)
            neighbours[target].add(plant)
    seen = {code}
    frontier = [code]
    while frontier:
        for neighbour in neighbours[frontier.pop()] - seen:
            seen.add(neighbour)
            frontier.append(neighbour)
    return seen


def _shorter_history_copy(dst: Path) -> Path:
    """Copy the mini deck to *dst* with its inflow history starting in
    ``_SHORTER_HISTORY_START``. Every case of this module is converted from this
    copy, so the cases a test compares share one history."""
    shutil.copytree(_DECK, dst)
    write_flag(dst / "dger.dat", "ANO INICIAL HIST", 21, _SHORTER_HISTORY_START)
    confhd = dst / "confhd.dat"
    lines = confhd.read_text(encoding="latin-1").splitlines(keepends=True)
    rows = lines[_HEADER_LINES:]
    # INIC.HIST sits in columns 59-62 of a confhd.dat row.
    assert all(row[58:62] == str(_HISTORY_START) for row in rows)
    shortened = [f"{row[:58]}{_SHORTER_HISTORY_START}{row[62:]}" for row in rows]
    confhd.write_text("".join(lines[:_HEADER_LINES] + shortened), encoding="latin-1")
    vazoes = dst / "vazoes.dat"
    months = (_SHORTER_HISTORY_START - _HISTORY_START) * 12
    vazoes.write_bytes(vazoes.read_bytes()[months * _VAZOES_RECORD_BYTES :])
    return dst


@pytest.fixture(scope="module")
def shorter_history_deck(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _shorter_history_copy(tmp_path_factory.mktemp("shorter") / "deck")


@pytest.fixture(scope="module")
def base_case(
    tmp_path_factory: pytest.TempPathFactory, shorter_history_deck: Path
) -> Path:
    case_dir = tmp_path_factory.mktemp("base") / "case"
    convert_newave_case(shorter_history_deck, case_dir)
    return case_dir


@pytest.fixture(scope="module")
def dropped(base_case: Path) -> dict[str, set[int]]:
    """A low, a middle and a high headwater, and the same for the thermals."""
    headwaters = _headwaters(base_case)
    thermals = sorted(names_by_id(base_case, "thermals"))
    return {
        "hydros": {headwaters[0], headwaters[len(headwaters) // 2], headwaters[-1]},
        "thermals": {thermals[0], thermals[len(thermals) // 2], thermals[-1]},
    }


@pytest.fixture(scope="module")
def reduced_case(
    tmp_path_factory: pytest.TempPathFactory,
    shorter_history_deck: Path,
    dropped: dict[str, set[int]],
) -> Path:
    root = tmp_path_factory.mktemp("reduced")
    deck = _deck_without(
        shorter_history_deck,
        root / "deck",
        hydros=dropped["hydros"],
        thermals=dropped["thermals"],
    )
    convert_newave_case(deck, root / "case")
    return root / "case"


@pytest.mark.parametrize("case", ["base_case", "reduced_case"])
def test_every_hydro_id_is_the_confhd_code_of_the_plant_it_names(
    case: str, request: pytest.FixtureRequest
) -> None:
    deck_names = _confhd_names(_DECK)

    for hydro_id, name in names_by_id(request.getfixturevalue(case), "hydros").items():
        assert deck_names.get(hydro_id) == name


@pytest.mark.parametrize("case", ["base_case", "reduced_case"])
def test_every_thermal_id_is_the_conft_code_of_the_plant_it_names(
    case: str, request: pytest.FixtureRequest
) -> None:
    deck_names = _conft_names(_DECK)

    for thermal_id, name in names_by_id(
        request.getfixturevalue(case), "thermals"
    ).items():
        assert deck_names.get(thermal_id) == name


def test_every_bus_id_is_its_sistema_subsystem_code(base_case: Path) -> None:
    assert names_by_id(base_case, "buses") == {
        1: "SUDESTE",
        2: "SUL",
        3: "NORDESTE",
        4: "NORTE",
        11: "NOFICT1",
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


def test_dropping_plants_leaves_the_data_of_the_other_cascades_as_it_was(
    base_case: Path, reduced_case: Path, dropped: dict[str, set[int]]
) -> None:
    touched = set().union(*(_cascade_of(code) for code in dropped["hydros"]))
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


def _fixed(*fields: tuple[int, str]) -> str:
    """A fixed-width line holding each text from its 0-based column on."""
    line = [" "] * 80
    for start, text in fields:
        line[start : start + len(text)] = text
    return "".join(line).rstrip()


def _months_after(month: _Month, count: int) -> _Month:
    total = month[0] * 12 + month[1] - 1 + count
    return total // 12, total % 12 + 1


def _iso(month: _Month) -> str:
    return f"{month[0]}-{month[1]:02d}-01"


def _deck_with_dated_entries(
    src: Path,
    dst: Path,
    *,
    filling_starts: _Month,
    thermal_enters: _Month,
    thermal_leaves_after: _Month,
) -> Path:
    """The deck with an ``exph.dat`` that has the filling hydro fill from
    *filling_starts* and an ``expt.dat`` whose ``POTEF`` windows open on
    *thermal_enters* for one thermal and close on *thermal_leaves_after* for
    another."""
    shutil.copytree(src, dst)
    name = _confhd_names(_DECK)[_FILLING_HYDRO]
    code = f"{_FILLING_HYDRO:4d}"
    filled = _months_after(filling_starts, _FILLING_MONTHS)
    exph = [
        " NUM  NOME        INICIO ENCH. DURACAO %VOL.MORTO  DATA ENTRADA POT.   MAQ.",
        " XXXX XXXXXXXXXXXX XX/XXXX      XX  XXX.X     XX/XXXX  XXXX.X  XX  X",
        "",
        _fixed(
            (0, code),
            (5, name),
            (18, f"{filling_starts[1]:02d}/{filling_starts[0]}"),
            (31, f"{_FILLING_MONTHS:2d}"),
            (35, "    0.0"),
        ),
        _fixed(
            (0, code),
            (5, name),
            (44, f"{filled[1]:02d}/{filled[0]}"),
            (52, "  50.0"),
            (60, " 1"),
            (64, "1"),
        ),
        "9999",
    ]
    expt = [
        " NUM   TIPO   MODIF  MI ANOI MF ANOF",
        " XXXX XXXXX XXXXXXXX XX XXXX XX XXXX",
        _fixed(
            (0, f"{_ENTERING_THERMAL:4d}"),
            (5, "POTEF"),
            (11, "  200.00"),
            (20, f"{thermal_enters[1]:02d} {thermal_enters[0]}"),
        ),
        _fixed(
            (0, f"{_LEAVING_THERMAL:4d}"),
            (5, "POTEF"),
            (11, "  640.00"),
            (20, f"{_BEFORE_THE_STUDY[1]:02d} {_BEFORE_THE_STUDY[0]}"),
            (28, f"{thermal_leaves_after[1]:02d} {thermal_leaves_after[0]}"),
        ),
    ]
    (dst / "exph.dat").write_text("\n".join(exph) + "\n", encoding="latin-1")
    (dst / "expt.dat").write_text("\n".join(expt) + "\n", encoding="latin-1")
    return dst


_ENTRIES: dict[str, dict[str, _Month]] = {
    "mid_horizon": {
        "filling_starts": (2028, 3),
        "thermal_enters": (2028, 1),
        "thermal_leaves_after": (2028, 12),
    },
    "a_year_later": {
        "filling_starts": (2029, 3),
        "thermal_enters": (2029, 1),
        "thermal_leaves_after": (2029, 12),
    },
    "before_the_study": {
        "filling_starts": (2025, 3),
        "thermal_enters": _BEFORE_THE_STUDY,
        "thermal_leaves_after": (2035, 12),
    },
}
_STUDY_MONTHS_BEFORE_THE_LATER_FILLING = 24


@pytest.fixture(scope="module")
def dated_cases(
    tmp_path_factory: pytest.TempPathFactory, shorter_history_deck: Path
) -> dict[str, Path]:
    """One case per entry of ``_ENTRIES``."""
    cases: dict[str, Path] = {}
    for label, dates in _ENTRIES.items():
        root = tmp_path_factory.mktemp(label)
        deck = _deck_with_dated_entries(shorter_history_deck, root / "deck", **dates)
        convert_newave_case(deck, root / "case")
        cases[label] = root / "case"
    return cases


@pytest.fixture(scope="module")
def cut_before_the_filling_case(
    tmp_path_factory: pytest.TempPathFactory, shorter_history_deck: Path
) -> Path:
    """The later deck on a study that ends before its hydro starts to fill."""
    root = tmp_path_factory.mktemp("cut")
    deck = _deck_with_dated_entries(
        shorter_history_deck, root / "deck", **_ENTRIES["a_year_later"]
    )
    convert_newave_case(
        deck, root / "case", study_months=_STUDY_MONTHS_BEFORE_THE_LATER_FILLING
    )
    return root / "case"


def _entry_stage(case_dir: Path) -> int:
    return entries_by_id(case_dir, "hydros", [_FILLING_HYDRO])[_FILLING_HYDRO][
        "entry_stage_id"
    ]


def _stages_with_capacity(case_dir: Path, thermal: int) -> set[int]:
    return {
        stage_id
        for stage_id, rows in rows_by_stage(
            case_dir, _THERMAL_BOUNDS, "thermal_id", thermal
        ).items()
        if any(row["max_generation_mw"] > 0.0 for row in rows)
    }


@pytest.mark.parametrize("label", ["mid_horizon", "a_year_later"])
def test_a_hydro_that_enters_mid_horizon_is_in_the_case_under_its_confhd_code(
    dated_cases: dict[str, Path], label: str
) -> None:
    case_dir = dated_cases[label]
    filled = _months_after(_ENTRIES[label]["filling_starts"], _FILLING_MONTHS)

    assert names_by_id(case_dir, "hydros")[_FILLING_HYDRO] == "ESTRELA"
    assert _entry_stage(case_dir) == stage_starting(case_dir, _iso(filled))
    assert 0 < _entry_stage(case_dir) < stage_count(case_dir)


def test_a_hydro_that_enters_mid_horizon_has_bounds_under_its_code_on_every_stage(
    dated_cases: dict[str, Path],
) -> None:
    case_dir = dated_cases["mid_horizon"]
    entry = _entry_stage(case_dir)

    bounds = rows_by_stage(case_dir, _HYDRO_BOUNDS, "hydro_id", _FILLING_HYDRO)

    assert bounds.keys() == set(range(stage_count(case_dir)))
    assert {
        stage_id
        for stage_id, (row,) in bounds.items()
        if row["max_generation_mw"] > 0.0
    } == set(range(entry, stage_count(case_dir)))


def test_a_hydro_in_service_before_the_study_enters_on_the_first_stage(
    dated_cases: dict[str, Path],
) -> None:
    assert _entry_stage(dated_cases["before_the_study"]) == 0


def test_a_hydro_whose_filling_the_study_ends_before_stays_under_its_code_and_never_enters(
    cut_before_the_filling_case: Path, base_case: Path
) -> None:
    case_dir = cut_before_the_filling_case

    assert _entry_stage(case_dir) == stage_count(case_dir)
    assert names_by_id(case_dir, "hydros") == names_by_id(base_case, "hydros") | {
        _FILLING_HYDRO: "ESTRELA"
    }
    assert names_by_id(case_dir, "thermals") == names_by_id(base_case, "thermals")


def test_a_hydro_with_no_filling_schedule_is_not_in_the_case(base_case: Path) -> None:
    assert _FILLING_HYDRO in _confhd_names(_DECK)
    assert _FILLING_HYDRO not in names_by_id(base_case, "hydros")


@pytest.mark.parametrize("label", sorted(_ENTRIES))
def test_a_plant_that_enters_or_leaves_on_any_date_moves_no_other_plant(
    base_case: Path, dated_cases: dict[str, Path], label: str
) -> None:
    case_dir = dated_cases[label]
    hydros = names_by_id(base_case, "hydros")

    assert min(hydros) < _FILLING_HYDRO < max(hydros)
    assert names_by_id(case_dir, "hydros") == hydros | {_FILLING_HYDRO: "ESTRELA"}
    assert names_by_id(case_dir, "thermals") == names_by_id(base_case, "thermals")
    assert names_by_id(case_dir, "buses") == names_by_id(base_case, "buses")


def test_a_hydro_that_enters_leaves_the_plants_it_does_not_drain_into_as_they_were(
    base_case: Path, dated_cases: dict[str, Path]
) -> None:
    case_dir = dated_cases["mid_horizon"]
    below = _confhd_downstream(_DECK)[_FILLING_HYDRO]
    others = sorted(names_by_id(base_case, "hydros").keys() - {below})

    assert entries_by_id(case_dir, "hydros", [*others, below]) == entries_by_id(
        base_case, "hydros", [*others, below]
    )
    assert_tables_agree_on(
        base_case, case_dir, "hydro_id", others, columns_may_differ=True
    )


def _sin_penalty_values_by_stage(case_dir: Path) -> dict[int, set[tuple]]:
    """The distinct values the SIN-uniform penalties give a hydro, by stage."""
    path = case_dir / _SIN_PENALTIES
    by_stage: dict[int, set[tuple]] = {}
    if not path.exists():
        return by_stage
    for row in pq.read_table(path).drop_columns(["hydro_id"]).to_pylist():
        by_stage.setdefault(row["stage_id"], set()).add(tuple(sorted(row.items())))
    return by_stage


@pytest.mark.parametrize("other", ["a_year_later", "before_the_study"])
def test_moving_the_date_a_hydro_enters_changes_no_other_hydro(
    dated_cases: dict[str, Path], other: str
) -> None:
    case_dir = dated_cases["mid_horizon"]
    moved_dir = dated_cases[other]
    others = sorted(names_by_id(case_dir, "hydros").keys() - {_FILLING_HYDRO})

    assert _entry_stage(moved_dir) != _entry_stage(case_dir)
    assert entries_by_id(moved_dir, "hydros", others) == entries_by_id(
        case_dir, "hydros", others
    )
    assert_tables_agree_on(
        case_dir,
        moved_dir,
        "hydro_id",
        others,
        columns_may_differ=True,
        skip={_SIN_PENALTIES},
    )
    for directory in (case_dir, moved_dir):
        assert all(
            len(values) == 1
            for values in _sin_penalty_values_by_stage(directory).values()
        )


def test_moving_the_date_a_hydro_enters_changes_its_bounds_between_the_two_dates_only(
    dated_cases: dict[str, Path],
) -> None:
    case_dir = dated_cases["mid_horizon"]
    moved_dir = dated_cases["a_year_later"]

    assert stages_that_differ(
        case_dir, moved_dir, _HYDRO_BOUNDS, "hydro_id", _FILLING_HYDRO
    ) == set(range(_entry_stage(case_dir), _entry_stage(moved_dir)))


@pytest.mark.parametrize("label", ["mid_horizon", "a_year_later"])
def test_a_thermal_that_enters_mid_horizon_has_capacity_from_its_entry_stage_on(
    dated_cases: dict[str, Path], label: str
) -> None:
    case_dir = dated_cases[label]
    entry = stage_starting(case_dir, _iso(_ENTRIES[label]["thermal_enters"]))

    assert 0 < entry < stage_count(case_dir)
    assert _stages_with_capacity(case_dir, _ENTERING_THERMAL) == set(
        range(entry, stage_count(case_dir))
    )


@pytest.mark.parametrize("label", ["mid_horizon", "a_year_later"])
def test_a_thermal_that_leaves_mid_horizon_has_capacity_up_to_its_last_stage(
    dated_cases: dict[str, Path], label: str
) -> None:
    case_dir = dated_cases[label]
    last = stage_starting(case_dir, _iso(_ENTRIES[label]["thermal_leaves_after"]))

    assert last < stage_count(case_dir) - 1
    assert _stages_with_capacity(case_dir, _LEAVING_THERMAL) == set(range(last + 1))


def test_a_thermal_in_service_before_the_study_has_capacity_on_every_stage(
    dated_cases: dict[str, Path],
) -> None:
    case_dir = dated_cases["before_the_study"]

    assert _stages_with_capacity(case_dir, _ENTERING_THERMAL) == set(
        range(stage_count(case_dir))
    )


def test_a_thermal_that_never_enters_keeps_its_conft_code_and_has_no_capacity(
    base_case: Path,
) -> None:
    bounds = rows_by_stage(base_case, _THERMAL_BOUNDS, "thermal_id", _ENTERING_THERMAL)

    assert names_by_id(base_case, "thermals")[_ENTERING_THERMAL] == "CAMPO GRANDE"
    assert bounds.keys() == set(range(stage_count(base_case)))
    assert not _stages_with_capacity(base_case, _ENTERING_THERMAL)


@pytest.mark.parametrize("label", sorted(_ENTRIES))
def test_thermals_that_enter_or_leave_change_no_other_thermal(
    base_case: Path, dated_cases: dict[str, Path], label: str
) -> None:
    case_dir = dated_cases[label]
    others = sorted(
        names_by_id(base_case, "thermals").keys()
        - {_ENTERING_THERMAL, _LEAVING_THERMAL}
    )

    assert entries_by_id(case_dir, "thermals", others) == entries_by_id(
        base_case, "thermals", others
    )
    assert_tables_agree_on(base_case, case_dir, "thermal_id", others)


def test_moving_the_dates_thermals_enter_and_leave_changes_their_bounds_between_the_dates_only(
    dated_cases: dict[str, Path],
) -> None:
    case_dir = dated_cases["mid_horizon"]
    moved_dir = dated_cases["a_year_later"]
    months = range(12)

    for thermal, first in (
        (_ENTERING_THERMAL, _ENTRIES["mid_horizon"]["thermal_enters"]),
        (
            _LEAVING_THERMAL,
            _months_after(_ENTRIES["mid_horizon"]["thermal_leaves_after"], 1),
        ),
    ):
        start = stage_starting(case_dir, _iso(first))
        assert stages_that_differ(
            case_dir, moved_dir, _THERMAL_BOUNDS, "thermal_id", thermal
        ) == {start + month for month in months}


#: File to the 0-based line of a row that declares a code, and the refusal.
_REPEATS = {
    "confhd.dat": (_HEADER_LINES, r"hydro plant codes \[\d+\] more than once in NUM"),
    "conft.dat": (_HEADER_LINES, r"thermal plant codes \[\d+\] more than once in NUM"),
    "sistema.dat": (7, r"submarket codes \[1\] more than once in NUM"),
}


def _deck_repeating_a_row(dst: Path, name: str) -> Path:
    shutil.copytree(_DECK, dst)
    index, _ = _REPEATS[name]
    lines = (dst / name).read_text(encoding="latin-1").splitlines(keepends=True)
    lines.insert(index + 1, lines[index])
    (dst / name).write_text("".join(lines), encoding="latin-1")
    return dst


@pytest.mark.parametrize("name", sorted(_REPEATS))
def test_a_repeated_code_is_refused_by_the_check_as_by_the_conversion(
    tmp_path: Path, name: str
) -> None:
    deck = _deck_repeating_a_row(tmp_path / "deck", name)

    result = run_preflight(deck)
    with pytest.raises(FieldParseError, match=_REPEATS[name][1]) as raised:
        convert_newave_case(deck, tmp_path / "case")

    assert raised.value.path == name
    assert not (tmp_path / "case" / "system").exists()
    assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
    (diagnostic,) = [d for d in result.diagnostics if d.code == "source-field-parse"]
    assert diagnostic.summary == str(raised.value)
    assert f"file: {name}" in diagnostic.notes
