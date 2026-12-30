"""Shared test helpers for building the source model case inputs without real file I/O.

``make_nw_files`` constructs a :class:`~novomodelo_bridge.newave.files.NewaveFiles`
with paths under a tmp dir (no filesystem access). ``make_case`` wraps it in a
:class:`~novomodelo_bridge.newave.case.NewaveCase` and pre-fills the requested cached reader
slots, so a converter under test reads the supplied mock objects instead of
parsing files. ``make_decomp_files``/``make_decomp_case`` are the DECOMP-track
twins, wrapping a :class:`~novomodelo_bridge.decomp.case.DecompCase`.
``hydro_with_group`` builds a ``hydros.json`` hydro
dict (no top-level ``bus_id``, one mirror ``unit_groups`` entry) for tests that
hand-build a hydro fixture rather than calling a converter. ``_FakeDadger``
is a decomp-side test double returning preset DataFrames for register
accessors, and ``branching_vazoes`` lays a scenario tree that branches before
its last stage over every inflow file read. These builders are referenced from two or more of
``tests/{cli,novomodelo,comparators,dashboard,decomp,newave}/``; a builder used by
only one of those directories lives in that directory's own ``conftest.py``
instead (e.g. the hydro/thermal/network entity-conversion fixtures in
``tests/newave/conftest.py``). Import them with ``from tests.conftest import
make_case``.
"""

from __future__ import annotations

import datetime
import functools
import importlib.util
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import MagicMock, patch

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from idecomp.decomp import Vazoes

from novomodelo_bridge.comparators.code_alignment import align_by_code, align_lines
from novomodelo_bridge.comparators.dataset import (
    SUMMARY_SCHEMA,
    TIDY_SCHEMA,
    ComparisonDataset,
)
from novomodelo_bridge.comparators.newave.alignment import NewaveAlignment
from novomodelo_bridge.core.hydro_units import build_mirror_unit_group
from novomodelo_bridge.core.tolerances import relative_tolerance
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.files import DecompFiles
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.network import DEFAULT_MICRO_PENALTIES
from novomodelo_bridge.newave.files import NewaveFiles
from novomodelo_bridge.novomodelo.case_writer import CaseWriter
from novomodelo_bridge.novomodelo.constraint_expr import GenericConstraintEcho

# Shared skip marker for tier-2 tests that need `novomodelo-python` (`import
# novomodelo`). It skips them in an environment installed without
# `novomodelo-python`. A test that imports `novomodelo` (directly or through a
# bridge function that does) carries it. Use ``find_spec`` (import-free) so
# this module stays importable without it. ``condition`` is passed by keyword
# (rather than positionally) so ``.kwargs["condition"]`` is introspectable.
# Import via ``from tests.conftest import requires_novomodelo_python``.
requires_novomodelo_python = pytest.mark.skipif(
    condition=importlib.util.find_spec("novomodelo") is None,
    reason=(
        "requires novomodelo-python, a core dev dependency; this environment is "
        "missing it (a deliberately novomodelo-free checkout)"
    ),
)


def has_writer_binding() -> bool:
    """Whether an installed novomodelo wheel exposes ``write_policy_checkpoint``.

    Checked via ``importlib.util.find_spec`` before any import — the same
    import-free-first convention as ``requires_novomodelo_python`` above — so
    calling this (or importing this module) never requires novomodelo to be
    installed. A novomodelo wheel older than the one that added the writer
    binding is import-able (``find_spec`` succeeds) but lacks the attribute;
    ``requires_writer_binding`` below turns that case into a clean SKIP
    instead of a runtime ``AttributeError``.
    """
    if importlib.util.find_spec("novomodelo") is None:
        return False
    import novomodelo

    return hasattr(novomodelo, "write_policy_checkpoint")


# Additional skip marker for tier-2 tests whose path calls an in-wheel
# binding newer than the mere import-ability ``requires_novomodelo_python``
# checks. Stack this alongside ``requires_novomodelo_python`` on any test that
# calls ``novomodelo.write_policy_checkpoint`` directly (or transitively via a
# helper that does), so an old-but-importable novomodelo wheel skips cleanly
# rather than failing at runtime with ``AttributeError``.
# Import via ``from tests.conftest import requires_writer_binding``.
requires_writer_binding = pytest.mark.skipif(
    condition=not has_writer_binding(),
    reason=(
        "requires a novomodelo-python wheel exposing the write_policy_checkpoint "
        "writer binding"
    ),
)

_BUS_DEFICIT_OVERRIDE_CASE = (
    Path(__file__).parent / "fixtures" / "novomodelo_bus_deficit_overrides"
)


@functools.cache
def has_bus_deficit_overrides() -> bool:
    """Whether the installed novomodelo wheel reads the bus-deficit override file.

    A wheel that ignores ``constraints/penalty_overrides_bus_deficit.parquet`` accepts
    it silently, so a version check cannot tell. The probe validates
    ``tests/fixtures/novomodelo_bus_deficit_overrides``, then a copy missing one
    required row; a reading wheel refuses the copy, an ignoring wheel accepts both.
    The fixture is novomodelo's ``d63-stage-varying-deficit`` deterministic example,
    generated by that example's parquet generator script. The change that pairs the
    bridge with a novomodelo release that reads the file deletes this probe, its
    marker and the fixture.
    """
    if importlib.util.find_spec("novomodelo") is None:
        return False
    import novomodelo.io

    if not novomodelo.io.validate(str(_BUS_DEFICIT_OVERRIDE_CASE))["valid"]:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        variant = Path(tmp) / "case"
        shutil.copytree(_BUS_DEFICIT_OVERRIDE_CASE, variant)
        relpath = "constraints/penalty_overrides_bus_deficit.parquet"
        table = pq.read_table(variant / relpath)
        kept = [
            row
            for row in table.to_pylist()
            if (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
            != (0, 1, 0, 1)
        ]
        CaseWriter(variant).write_parquet(
            relpath, pa.Table.from_pylist(kept, schema=table.schema)
        )
        return not novomodelo.io.validate(str(variant))["valid"]


# Stack on ``requires_novomodelo_python`` so a missing wheel reports its own reason.
requires_bus_deficit_overrides = pytest.mark.skipif(
    condition=not has_bus_deficit_overrides(),
    reason=(
        "requires a novomodelo-python wheel that reads "
        "constraints/penalty_overrides_bus_deficit.parquet"
    ),
)


def solve_stage_deficit_costs(case: Path, out: Path) -> dict[tuple[int, int], float]:
    """Solve *case* into *out*; each simulated stage's ``deficit_cost`` (R$, not
    discounted), keyed by ``(scenario_id, stage_id)``."""
    import novomodelo.run

    novomodelo.run.run(str(case), output_dir=str(out))
    rows = pa.concat_tables(
        [
            pq.ParquetFile(path).read(
                columns=["scenario_id", "stage_id", "block_id", "deficit_cost"]
            )
            for path in sorted((out / "simulation" / "costs").rglob("*.parquet"))
        ]
    ).to_pylist()
    return {
        (row["scenario_id"], row["stage_id"]): row["deficit_cost"]
        for row in rows
        if row["block_id"] is None
    }


class FloatDigitsKwargs(TypedDict, total=False):
    float_digits: int | None


def case_json_floats(case_dir: Path) -> list[float]:
    """Every float literal in the JSON files of a converted case directory."""
    floats: list[float] = []

    def walk(value: object) -> None:
        if isinstance(value, float):
            floats.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for path in sorted(case_dir.rglob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")))
    return floats


def geometry_gaps(case_dir: Path) -> list[tuple[str, float, float, float, float]]:
    """``(name, declared_min, declared_max, geometry_min, geometry_max)`` of each
    hydro whose ``hydro_geometry.parquet`` rows do not span the storage range
    its ``hydros.json`` entry declares, as novomodelo's 1e-9 relative rule reads it."""
    geometry = pq.read_table(case_dir / "system" / "hydro_geometry.parquet")
    sampled: dict[int, list[float]] = {}
    for row in geometry.to_pylist():
        sampled.setdefault(row["hydro_id"], []).append(row["volume_hm3"])
    hydros = json.loads(
        (case_dir / "system" / "hydros.json").read_text(encoding="utf-8")
    )["hydros"]
    gaps: list[tuple[str, float, float, float, float]] = []
    for hydro in hydros:
        if hydro["id"] not in sampled:
            continue
        low = hydro["reservoir"]["min_storage_hm3"]
        high = hydro["reservoir"]["max_storage_hm3"]
        first, last = min(sampled[hydro["id"]]), max(sampled[hydro["id"]])
        below = low < first - relative_tolerance(first)
        above = high > last + relative_tolerance(last)
        if below or above:
            gaps.append((hydro["name"], low, high, first, last))
    return gaps


def plotly_payloads(html: str) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """The traces and layout of every ``Plotly.newPlot(`` call in *html*, in order."""
    decoder = json.JSONDecoder()
    payloads: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
    for call in re.finditer(r"Plotly\.newPlot\([^,]*, ", html):
        traces, end = decoder.raw_decode(html, call.end())
        layout, _ = decoder.raw_decode(html, end + 2)
        payloads.append((traces, layout))
    return payloads


def _title_text(title: Any) -> str:
    return str(title.get("text", "") if isinstance(title, dict) else title or "")


def _x_axis_suffixes(layout: dict[str, Any]) -> list[str]:
    numbered = [
        (int(match[1] or 1), match[1])
        for key in layout
        if (match := re.fullmatch(r"xaxis(\d*)", key))
    ]
    return [suffix for _, suffix in sorted(numbered)]


def stage_chart_payloads(html: str) -> list[tuple[str, dict[str, Any]]]:
    """The ``(title, layout)`` of each chart in *html* with a stage x axis."""
    return [
        (_title_text(layout.get("title")), layout)
        for _, layout in plotly_payloads(html)
        if any(
            _title_text(layout[f"xaxis{s}"].get("title")).startswith("Stage")
            for s in _x_axis_suffixes(layout)
        )
    ]


def x_axis_refs(layout: dict[str, Any]) -> list[tuple[str, str]]:
    """The ``(xref, yref)`` a shape uses to span each x axis of *layout*, in axis order."""
    return [(f"x{s}", f"y{s} domain") for s in _x_axis_suffixes(layout)]


def study_end_lines(layout: dict[str, Any], study_months: int) -> list[tuple[str, str]]:
    """The ``(xref, yref)`` of each dotted line of *layout* at the end of the study."""
    return [
        (shape["xref"], shape["yref"])
        for shape in layout.get("shapes", [])
        if shape.get("line", {}).get("dash") == "dot"
        and shape.get("x0") == study_months - 0.5
    ]


@pytest.fixture
def decomp_mini_deck() -> Path:
    """Path to the committed DECOMP mini-deck under ``tests/decks/decomp_mini/``.

    A tier-2 end-to-end test converts this deck with the real
    ``convert_decomp_case`` and validates the result with the real
    ``novomodelo.io.validate`` — see ``tests/decomp/test_convert_decomp_e2e.py``.
    """
    return DECOMP_MINI_DECK


@pytest.fixture(scope="session")
def decomp_mini_case() -> DecompCase:
    """The DECOMP mini-deck parsed once per session; tests must not mutate it."""
    return DecompCase.from_directory(DECOMP_MINI_DECK)


class _BranchingVazoes:
    """A parsed inflow file whose probability table branches at stage 3.

    idecomp derives the tree from the file's nodes, so the branch is laid over
    the parsed file instead of written into it.
    """

    def __init__(self, vazoes: Vazoes) -> None:
        self._vazoes = vazoes
        prob = vazoes.probabilidades
        assert prob is not None
        third = prob["estagio"] == 3
        self.probabilidades = pd.concat(
            [
                prob.assign(probabilidade=prob["probabilidade"].where(~third, 0.5)),
                pd.DataFrame(
                    [{"estagio": 3, "no": 6, "cenario": 2, "probabilidade": 0.5}]
                ),
            ],
            ignore_index=True,
        )

    def __getattr__(self, name: str) -> object:
        return getattr(self._vazoes, name)


@contextmanager
def branching_vazoes() -> Generator[None]:
    """Read every inflow file with a tree that branches at stage 3, before the
    last stage of the DECOMP mini-deck."""
    real_read = Vazoes.read

    def read(path: str) -> _BranchingVazoes:
        return _BranchingVazoes(real_read(path))

    with patch.object(Vazoes, "read", side_effect=read):
        yield


DECOMP_MINI_DECK = Path(__file__).parent / "decks" / "decomp_mini"
NEWAVE_MINI_DECK = Path(__file__).parent / "decks" / "newave_mini"

#: A result table a finished run of each track writes and ``compare`` does not
#: read: an empty one passes ``require_run_results`` and leaves a comparison
#: that runs for real unchanged.
_UNREAD_RUN_TABLE = {"newave": "MEDIAS-REE.CSV", "decomp": "dec_oper_usie.csv"}


def finished_run(directory: Path, track: str) -> Path:
    """*directory*, created if absent, holding a result table of a finished
    *track* run, as ``compare`` requires of its source directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _UNREAD_RUN_TABLE[track]).touch()
    return directory


def empty_newave_alignment() -> NewaveAlignment:
    """An alignment with no entity on either side."""
    nothing = align_by_code("none", [], [])
    return NewaveAlignment(
        hydros=nothing,
        thermals=nothing,
        buses=nothing,
        lines=align_lines([], [], nothing),
    )


def finished_run_copy(deck: Path, destination: Path, track: str) -> Path:
    """A copy of *deck* at *destination*, made a :func:`finished_run`."""
    shutil.copytree(deck, destination)
    return finished_run(destination, track)


@pytest.fixture
def decomp_mini_run(tmp_path: Path) -> Path:
    """A copy of the DECOMP mini-deck holding a finished run's result table."""
    return finished_run_copy(DECOMP_MINI_DECK, tmp_path / "decomp_run", "decomp")


@pytest.fixture
def newave_mini_run(tmp_path: Path) -> Path:
    """A copy of the NEWAVE mini-deck holding a finished run's result table."""
    return finished_run_copy(NEWAVE_MINI_DECK, tmp_path / "newave_run", "newave")


@pytest.fixture
def newave_mini_deck() -> Path:
    """Path to the committed NEWAVE mini-deck under ``tests/decks/newave_mini/``.

    A tier-2 end-to-end test converts this deck with the real
    ``convert_newave_case`` and validates the result with the real
    ``novomodelo.io.validate`` — see ``tests/newave/test_convert_newave_e2e.py``.
    """
    return NEWAVE_MINI_DECK


def _fixed(width: int, *fields: tuple[int, str]) -> str:
    buf = [" "] * width
    for start, text in fields:
        buf[start : start + len(text)] = text
    return "".join(buf).rstrip()


_EXPH_HEADER = (
    " NUM  NOME        INICIO ENCH. DURACAO %VOL.MORTO  DATA ENTRADA POT.   MAQ. CONJ.",
    " XXXX XXXXXXXXXXXX XX/XXXX      XX  XXX.X     XX/XXXX  XXXX.X  XX  X",
)
_EXPH_PLANTS = (
    (
        ((0, " 260"), (5, "ESTRELA"), (18, "03/2030"), (31, " 4"), (35, "    0.0")),
        (
            (0, " 260"),
            (5, "ESTRELA"),
            (44, "07/2030"),
            (52, "  50.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
    (
        (
            (0, "  96"),
            (5, "FOZ DO PRATA"),
            (18, "06/2029"),
            (31, " 6"),
            (35, "    0.0"),
        ),
        (
            (0, "  96"),
            (5, "FOZ DO PRATA"),
            (44, "12/2029"),
            (52, "  50.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
    (
        (
            (0, "   9"),
            (5, "JAGUARA"),
            (44, "03/2030"),
            (52, " 106.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
)
_EXPT_HEADER = (
    " NUM   TIPO   MODIF  MI ANOI MF ANOF",
    " XXXX XXXXX XXXXXXXX XX XXXX XX XXXX",
)
_EXPT_ROWS = (
    (
        (0, " 491"),
        (5, "POTEF"),
        (11, "  200.00"),
        (20, "01 2030"),
        (37, "CAMPO GRANDE"),
    ),
    (
        (0, "   1"),
        (5, "GTMIN"),
        (11, "    0.00"),
        (20, "01 2030"),
        (28, "12 2030"),
        (37, "ANGRA 1"),
    ),
)

_CUT_EXPH_PLANTS = (
    (
        ((0, " 260"), (5, "ESTRELA"), (18, "03/2032"), (31, " 4"), (35, "    0.0")),
        (
            (0, " 260"),
            (5, "ESTRELA"),
            (44, "07/2032"),
            (52, "  50.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
    (
        (
            (0, "  96"),
            (5, "FOZ DO PRATA"),
            (18, "10/2031"),
            (31, " 6"),
            (35, "    0.0"),
        ),
        (
            (0, "  96"),
            (5, "FOZ DO PRATA"),
            (44, "04/2032"),
            (52, "  50.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
    (
        (
            (0, "   9"),
            (5, "JAGUARA"),
            (44, "03/2032"),
            (52, " 106.0"),
            (60, " 1"),
            (64, "1"),
        ),
    ),
)
_CUT_EXPT_ROWS = (
    (
        (0, " 491"),
        (5, "POTEF"),
        (11, "  200.00"),
        (20, "01 2032"),
        (37, "CAMPO GRANDE"),
    ),
    (
        (0, "   1"),
        (5, "GTMIN"),
        (11, "    0.00"),
        (20, "01 2032"),
        (28, "12 2032"),
        (37, "ANGRA 1"),
    ),
)


def _write_entry_overlay(
    dst: Path,
    plants: tuple[tuple[tuple[tuple[int, str], ...], ...], ...],
    expt_rows: tuple[tuple[tuple[int, str], ...], ...],
) -> Path:
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    exph = [*_EXPH_HEADER, ""]
    for plant in plants:
        exph += [*(_fixed(70, *row) for row in plant), "9999"]
    expt = [*_EXPT_HEADER, *(_fixed(80, *row) for row in expt_rows)]
    (dst / "exph.dat").write_text("\n".join(exph) + "\n", encoding="utf-8")
    (dst / "expt.dat").write_text("\n".join(expt) + "\n", encoding="utf-8")
    return dst


def write_dormant_overlay(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with an ``exph.dat`` and an ``expt.dat``
    that bring entries in after the transition of a 36-month study (2029-08):
    a filling not started (ESTRELA, 260), a filling in progress (FOZ DO PRATA,
    96), one machine of an existing plant (JAGUARA, 9) and a POTEF thermal
    (CAMPO GRANDE, 491), plus a GTMIN change (ANGRA 1, 1) that is only counted.
    """
    return _write_entry_overlay(dst, _EXPH_PLANTS, _EXPT_ROWS)


def write_cut_months_overlay(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with an ``exph.dat`` and an ``expt.dat``
    whose entries are dated after the end of a case with one post-study year
    (2031-12): a filling not started (ESTRELA, 260), a filling in progress (FOZ DO
    PRATA, 96), one machine of an existing plant (JAGUARA, 9) and a POTEF thermal
    (CAMPO GRANDE, 491), plus a GTMIN change (ANGRA 1, 1).
    """
    return _write_entry_overlay(dst, _CUT_EXPH_PLANTS, _CUT_EXPT_ROWS)


def write_post_study_copy(dst: Path, years: int) -> Path:
    """Copy the NEWAVE mini deck to *dst* with *years* in the ``dger.dat``
    ``num_anos_pos_estudo`` (the line above ``No. DE ANOS POS FINAL``): the deck
    NEWAVE would run with *years* post-study years.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    path = dst / "dger.dat"
    lines = path.read_bytes().decode("latin-1").splitlines(keepends=True)
    (index,) = (
        i
        for i, line in enumerate(lines)
        if line.startswith("No. DE ANOS POS ") and "FINAL" not in line
    )
    lines[index] = f"{lines[index][:21]}{years:>4}{lines[index][25:]}"
    path.write_bytes("".join(lines).encode("latin-1"))
    return dst


def write_hydro_coded_1004_copy(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with hydro plant 4 (``FUNIL-GRANDE``)
    coded 1004 in ``confhd.dat``, a code in the coupling auxiliary range that
    ``convert newave`` and ``check newave`` refuse.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    confhd = dst / "confhd.dat"
    text = confhd.read_text(encoding="latin-1")
    record = "    4 FUNIL-GRANDE"
    assert text.count(record) == 1
    confhd.write_text(text.replace(record, " 1004 FUNIL-GRANDE"), encoding="latin-1")
    return dst


def write_flag(path: Path, prefix: str, start: int, value: int) -> None:
    """Write *value* in the 4-wide field at column *start* of the line of the
    fixed-column deck file *path* that begins with *prefix*."""
    lines = path.read_bytes().decode("latin-1").splitlines(keepends=True)
    (index,) = (i for i, line in enumerate(lines) if line.startswith(prefix))
    lines[index] = f"{lines[index][:start]}{value:>4}{lines[index][start + 4 :]}"
    path.write_bytes("".join(lines).encode("latin-1"))


def write_canal_floor_deck(
    dst: Path, *lines: str, canal_desvio: int = 1, drop_vazmin: int = 0
) -> Path:
    """Copy the NEWAVE mini deck to *dst* with a ``modif.dat`` holding *lines*,
    ``CANAL DE DESVIO`` set to *canal_desvio* and ``DESCONSIDERA VAZMIN`` to
    *drop_vazmin* in ``dger.dat``. Plants 118 and 124 carry MODIF 1 in
    ``confhd.dat``, plant 21 carries MODIF 0.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    header = (" P.CHAVE  MODIFICACOES E INDICES", " XXXXXXXX XXXXXXXXXXXXXXXXXXXXX")
    (dst / "modif.dat").write_text(
        "\n".join([*header, *lines]) + "\n", encoding="utf-8"
    )
    write_flag(dst / "dger.dat", "CANAL DE DESVIO", 21, canal_desvio)
    write_flag(dst / "dger.dat", "DESCONSIDERA VAZMIN", 21, drop_vazmin)
    return dst


def write_vazmaxt_overlay(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with a ``modif.dat`` that caps SERRA
    FACAO (21) at 300 m³/s from 2027-01 and at 200 m³/s from 2027-07, MODIF 1 for
    it in ``confhd.dat`` and ``REST. DEFL. MAXIMA`` 1 in ``dger.dat``.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    modif = (
        " P.CHAVE  MODIFICACOES E INDICES",
        " XXXXXXXX XXXXXXXXXXXXXXXXXXXXX",
        _fixed(80, (0, " USINA"), (9, "  21"), (14, "SERRA FACAO")),
        *(
            _fixed(
                80,
                (0, " VAZMAXT"),
                (10, f"{month:>2}"),
                (13, f"{year}"),
                (18, f"{cap:7.2f}"),
            )
            for month, year, cap in ((1, 2027, 300.0), (7, 2027, 200.0))
        ),
    )
    (dst / "modif.dat").write_text("\n".join(modif) + "\n", encoding="utf-8")
    for name, prefix, start in (
        ("confhd.dat", "   21 SERRA FACAO", 49),  # start column of the 4-wide flag
        ("dger.dat", "REST. DEFL. MAXIMA", 21),
    ):
        write_flag(dst / name, prefix, start, 1)
    return dst


def write_rhq_overlay(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with a ``restricao-vazao.csv``, named
    in ``indices.csv``, whose constraint 1 keeps the summed outflow of BATALHA
    (20) and SERRA FACAO (21) at or above 125 m³/s in every block of the study
    years, and ``REST.HID. VAZAO(RHQ)`` 1 in ``dger.dat``.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    rows = (
        "&RHQ; cod_rest; formula",
        "RHQ ; 1; qdef(20) + qdef(21)",
        "&RHQ-HORIZ-PER; cod_rest; data_ini; data_fim",
        "RHQ-HORIZ-PER ; 1; 2026/08; 2030/12",
        "&RHQ-LIM-FORM-PER-PAT; cod_rest; data_ini; data_fim; patamar; lim_inf; lim_sup",
        *(
            f"RHQ-LIM-FORM-PER-PAT ; 1; 2026/08; 2030/12; {block}; 125.0; 1.1e30"
            for block in (1, 2, 3)
        ),
    )
    (dst / "restricao-vazao.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with (dst / "indices.csv").open("a", encoding="utf-8") as index:
        index.write("RESTRICAO-VAZAO ; ; restricao-vazao.csv\n")
    write_flag(dst / "dger.dat", "REST.HID. VAZAO(RHQ)", 21, 1)
    return dst


#: The eight (label, value) pairs of the ``micropenalidades.dat`` in the CEPEL
#: user-guide NEWAVE deck, in file order, with the deck's ``TURBINMENTO`` spelling.
MICROPENALIDADES_GUIDE_ENTRIES: tuple[tuple[str, str], ...] = (
    ("INTERCAMBIO", ".000273"),
    ("VERTIMENTO FIO DAGUA", ".000300"),
    ("VERTIMENTO CONTROLAVEL", ".000327"),
    ("VERTIMENTO EM PERIODOS INDIV.", ".000300"),
    ("TURBINMENTO EM PERIODOS INDIV.", ".000333"),
    ("CORTE DE GERACAO EOLICA", ".000344"),
    ("EXCESSO DE ENERGIA", ".000355"),
    ("VOLUME DESV. CANAL DE DESVIO", ".000000"),
)


def write_micropenalidades(path: Path, entries: Sequence[tuple[str, str]]) -> Path:
    """Write a ``micropenalidades.dat`` at *path*: the header line, then each
    ``(label, value)`` pair with the label padded to column 32 and the value text
    as given, so a blank value or the guide deck's spelling can be written.
    """
    lines = [
        "MICRO-PENALIDADES ($/MWh)       XX.XXXX",
        *(label.ljust(32) + value for label, value in entries),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="iso-8859-1")
    return path


def write_micropenalties_overlay(dst: Path) -> Path:
    """Copy the NEWAVE mini deck to *dst* with a ``micropenalidades.dat`` that
    gives every micro-penalty the converter uses a value other than NEWAVE's
    default, and 0 to ``VOLUME DESV. CANAL DE DESVIO``.
    """
    shutil.copytree(NEWAVE_MINI_DECK, dst)
    write_micropenalidades(
        dst / "micropenalidades.dat",
        (
            ("INTERCAMBIO", ".000280"),
            ("VERTIMENTO FIO DAGUA", ".000300"),
            ("VERTIMENTO CONTROLAVEL", ".000327"),
            ("VERTIMENTO EM PERIODOS INDIV.", ".000310"),
            ("TURBINAMENTO EM PERIODOS INDIV.", ".000340"),
            ("CORTE DE GERACAO EOLICA", ".000344"),
            ("EXCESSO DE ENERGIA", ".000360"),
            ("VOLUME DESV. CANAL DE DESVIO", ".000000"),
        ),
    )
    return dst


def write_filling_overlay(dst: Path) -> Path:
    """Copy the DECOMP mini deck to *dst* with CAMARGOS (1) starting below its
    minimum storage: ``UH`` field 7 gives 3 and field 8 a dead volume of 60 hm³,
    ``VM`` a filling rate of 60 m³/s in each of the first two stages, and ``DF``
    a bottom outflow of 10 m³/s in each.
    """
    shutil.copytree(DECOMP_MINI_DECK, dst)
    path = dst / "dadger.rv2"
    lines = path.read_bytes().decode("latin-1").splitlines(keepends=True)
    (index,) = (i for i, line in enumerate(lines) if line.startswith("UH    1 "))
    eol = "\r\n" if lines[index].endswith("\r\n") else "\n"
    lines[index : index + 1] = [
        f"UH    1  10        96.13               1     3          60.{eol}",
        f"VM    1    60.  60.{eol}",
        f"DF    1    10.  10.{eol}",
    ]
    path.write_bytes("".join(lines).encode("latin-1"))
    return dst


def write_stage_level_findings_copy(dst: Path) -> Path:
    """Copy the DECOMP mini deck to *dst* with ``AC`` edits in ``dadger.rv2``:

    - JIRAU (285)'s ``COTVOL`` for ``ABR 1 2026`` lowered from 90.00 to
      82.50 m, below the foot of its ``hidr.dat`` curve, so stage 3 lies below
      its ``hidr.dat`` minimum volume;
    - BELO MONTE (288)'s ``VOLMIN`` and ``VOLMAX`` for ``MAR 1 2026`` raised
      from 2244.02 to 2260.00 hm³, a level whose cota lies about 0.045 m above
      the ``COTVOL`` level on stages 0-1;
    - a ``COTVOL`` added for ITUTINGA (2), 885.00 m from ``MAR 3 2026`` and
      886.00 m from ``ABR 1 2026``, and one for ESTREITO (8), 620.00 m from
      ``MAR 1 2026``, above its tailrace so that ``novomodelo.io.validate``
      accepts the copy. Both plants have ``hidr.dat`` minimum volume equal to
      maximum, so the conversion does not follow these levels: ITUTINGA's
      differ from its first stage's on stages 2-3, ESTREITO's is the same on
      every stage.
    """
    shutil.copytree(DECOMP_MINI_DECK, dst)
    path = dst / "dadger.rv2"
    lines = path.read_bytes().decode("latin-1").splitlines(keepends=True)

    def line_index(prefix: str, month: str) -> int:
        matches = [
            i
            for i, line in enumerate(lines)
            if line.startswith(prefix) and line.rstrip().endswith(month)
        ]
        assert len(matches) == 1
        return matches[0]

    for prefix, month, old, new in (
        ("AC  285  COTVOL        1", "ABR  1 2026", "90.00", "82.50"),
        ("AC  288  VOLMIN", "MAR  1 2026", "2244.02", "2260.00"),
        ("AC  288  VOLMAX", "MAR  1 2026", "2244.02", "2260.00"),
    ):
        index = line_index(prefix, month)
        assert lines[index].count(old) == 1
        lines[index] = lines[index].replace(old, new)
    anchor = line_index("AC  285  COTVOL        5", "ABR  1 2026")
    eol = "\r\n" if lines[anchor].endswith("\r\n") else "\n"
    lines[anchor + 1 : anchor + 1] = [
        f"AC  {code:>3}  COTVOL        {ordem}"
        f"{level if ordem == 1 else 0.0:>15.2f}{'':30}{month}{eol}"
        for code, month, level in (
            (2, "MAR  3 2026", 885.0),
            (2, "ABR  1 2026", 886.0),
            (8, "MAR  1 2026", 620.0),
        )
        for ordem in range(1, 6)
    ]
    path.write_bytes("".join(lines).encode("latin-1"))
    return dst


def write_october_ac_levels_copy(dst: Path) -> Path:
    """Copy the DECOMP mini deck to *dst* with the ``AC`` levels of the October
    2026 PMO in ``dadger.rv2``, below the plants' ``hidr.dat`` minimum volume:

    - JIRAU (285)'s ``COTVOL`` at 82.50 m on every stage;
    - BELO MONTE (288)'s and PIMENTAL (314)'s ``COTVOL`` at 95.32 m, and their
      ``VOLMIN``, ``VOLMAX``, ``VSVERT`` and ``VMDESV`` at 1715.01 hm³, on
      every stage.
    """
    shutil.copytree(DECOMP_MINI_DECK, dst)
    path = dst / "dadger.rv2"
    lines = path.read_bytes().decode("latin-1").splitlines(keepends=True)
    xingu_levels = ("96.91", "96.89")
    xingu_volumes = ("2244.02", "2236.88")
    edits = (
        ("AC  285  COTVOL        1", ("90.00",), "82.50"),
        ("AC  288  COTVOL        1", xingu_levels, "95.32"),
        ("AC  314  COTVOL        1", xingu_levels, "95.32"),
        *(
            (f"AC  {code}  {record}", xingu_volumes, "1715.01")
            for code in (288, 314)
            for record in ("VOLMIN", "VOLMAX", "VSVERT", "VMDESV")
        ),
    )
    edited = 0
    for index, line in enumerate(lines):
        for prefix, olds, new in edits:
            if line.startswith(prefix):
                (old,) = [old for old in olds if old in line]
                assert line.count(old) == 1
                lines[index] = line.replace(old, new)
                edited += 1
    assert edited == 24
    path.write_bytes("".join(lines).encode("latin-1"))
    return dst


# Overlay decks ``test_every_emitted_field_is_documented`` converts after each
# track's mini deck, so a field only an overlay writes must be documented.
LINEAGE_OVERLAYS: dict[str, tuple[Callable[[Path], Path], ...]] = {
    "newave": (write_vazmaxt_overlay, write_rhq_overlay, write_micropenalties_overlay),
    "decomp": (write_filling_overlay,),
}


@pytest.fixture
def dumb_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force a plain, fixed-width terminal for tests that read Typer's Rich output.

    Typer's Rich help (``rich_markup_mode="rich"``) renders its options table
    from the detected terminal. On CI, GitHub Actions sets
    ``GITHUB_ACTIONS``/``FORCE_COLOR``, pushing Rich into "force terminal" mode;
    inside Typer's ``CliRunner`` (whose captured stream is not a real tty) that
    path renders an *empty* options box, so option-presence assertions pass
    locally but fail on CI. ``TERM=dumb`` makes Rich treat the captured output as
    a plain, fixed-width stream and emit the help content deterministically.

    Forced terminal mode also styles usage errors, splitting the text a test
    looks for with ANSI codes. Only tests that read help or usage-error text opt
    in (via this fixture) so the fixed width does not perturb width-sensitive
    rendering in the rest of the suite.
    The real CLI, writing to a normal stdout, is unaffected.
    """
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("COLUMNS", "80")


@pytest.fixture(autouse=True)
def _restore_novomodelo_bridge_logger() -> Iterator[None]:
    """Snapshot/restore the ``novomodelo_bridge`` logger around every test.

    ``cli._configure_logging`` flips ``propagate``/level for a run, and the CLI's
    Typer ``CliRunner`` tests invoke the app directly (bypassing ``main``'s restore),
    so without this fixture that state would leak into a later ``caplog``-by-logger
    test in the same interpreter and silently swallow its records.
    """
    pkg = logging.getLogger("novomodelo_bridge")
    prior_propagate = pkg.propagate
    prior_level = pkg.level
    try:
        yield
    finally:
        pkg.propagate = prior_propagate
        pkg.setLevel(prior_level)


_REQUIRED = (
    "dger",
    "confhd",
    "conft",
    "sistema",
    "clast",
    "term",
    "ree",
    "patamar",
    "hidr",
    "vazoes",
)
_OPTIONAL = (
    "modif",
    "ghmin",
    "penalid",
    "vazpast",
    "dsvagua",
    "curva",
    "expt",
    "exph",
    "manutt",
    "c_adic",
    "cvar",
    "agrint",
    "re_dat",
    "volref_saz",
    "shist",
    "adterm",
    "micropenalidades",
    "libs_index",
    "polinjus",
    "volumes_referencia",
    "tratamento_fpha",
    "restricao_eletrica",
    "restricao_vazao",
    "restricao_vazao_limites_lpp",
    "estacao_bombeamento",
    "estacao_bombeamento_submercado",
)


def make_nw_files(tmp_path: Path, **overrides: Path | None) -> NewaveFiles:
    """Build a ``NewaveFiles`` pointing into *tmp_path*; no I/O.

    Required files default to ``tmp_path / "<name>.dat"`` and optional files to
    ``None``. Pass any attribute as a keyword to override (e.g.
    ``make_nw_files(tmp_path, cvar=tmp_path / "cvar.dat")``).
    """
    fields: dict[str, Path | None] = {"directory": tmp_path}
    for name in _REQUIRED:
        fields[name] = tmp_path / f"{name}.dat"
    for name in _OPTIONAL:
        fields[name] = None
    fields.update(overrides)
    # ty cannot tie the keyword names computed from _REQUIRED/_OPTIONAL to the Path fields
    return NewaveFiles(**fields)  # ty: ignore[invalid-argument-type]


def modif_mock(*blocks: tuple[int, list]) -> MagicMock:
    """A ``Modif`` stand-in holding one ``USINA`` block per ``(code, records)``,
    in order; ``modificacoes_usina`` returns a plant's first block, as inewave's."""
    modif = MagicMock()
    data: list = []
    first_blocks: dict[int, list] = {}
    for code, records in blocks:
        usina = MagicMock()
        type(usina).__name__ = "USINA"
        usina.codigo = code
        data.extend([usina, *records])
        first_blocks.setdefault(code, list(records))
    modif.data = data
    modif.usina.return_value = pd.DataFrame(
        {"codigo": [code for code, _ in blocks], "nome": [""] * len(blocks)}
    )
    modif.modificacoes_usina.side_effect = lambda code: first_blocks.get(code, [])
    return modif


def make_case(files_or_tmp: NewaveFiles | Path, **parsed: Any) -> NewaveCase:
    """Build a ``NewaveCase`` with the given parsed readers pre-cached.

    *files_or_tmp* is either a ``NewaveFiles`` or a tmp dir (then
    ``make_nw_files`` builds one). Each ``parsed`` keyword sets the matching
    cached-property slot directly, so accessing e.g. ``case.dger`` returns the
    supplied object without parsing. Pass ``cvar=None`` to force an optional
    reader to the absent state.

    Passing ``modif`` without ``confhd`` installs a ``confhd`` listing one plant
    per ``modif`` block code with ``usina_modificada`` 1, since NEWAVE applies a
    ``modif.dat`` block only to a plant flagged modified.
    """
    files = (
        files_or_tmp
        if isinstance(files_or_tmp, NewaveFiles)
        else make_nw_files(files_or_tmp)
    )
    case = NewaveCase(files=files)
    for name, value in parsed.items():
        case.__dict__[name] = value
    # ``case.active_hydros``/``case.id_map`` consult the hidr cadastro to
    # decide which orphaned FICT reservoirs to keep. Tests that don't exercise
    # that path get a default empty-cadastro hidr so those accessors don't try
    # to read a real binary hidr.dat (an empty cadastro keeps the historical
    # "exclude all FICT" behavior). Tests needing real geometry pass ``hidr=``.
    if "hidr" not in parsed:
        default_hidr = MagicMock()
        default_hidr.cadastro = pd.DataFrame()
        case.__dict__["hidr"] = default_hidr
    if "confhd" not in parsed and parsed.get("modif") is not None:
        blocks = parsed["modif"].usina(df=True).drop_duplicates("codigo")
        default_confhd = MagicMock()
        default_confhd.usinas = pd.DataFrame(
            {
                "codigo_usina": blocks["codigo"].astype(int).to_numpy(),
                "nome_usina": blocks["nome"].to_numpy(),
                "usina_modificada": 1,
            }
        )
        case.__dict__["confhd"] = default_confhd
    return case


_DECOMP_REQUIRED = ("dadger", "vazoes", "hidr")
_DECOMP_OPTIONAL = (
    "dadgnl",
    "renovaveis",
    "polinjus",
    "libs_restricao_eletrica",
    "cortesh",
    "cortes",
    "libs_index",
)


def make_decomp_files(tmp_path: Path, **overrides: Any) -> DecompFiles:
    """Build a ``DecompFiles`` pointing into *tmp_path*; no I/O.

    Required paths default to ``tmp_path / "<name>"``, optional paths to
    ``None``, and ``revision`` to ``"rv0"``. Pass any attribute as a keyword
    to override (e.g. ``make_decomp_files(tmp_path, dadgnl=tmp_path /
    "dadgnl.rv0")``).
    """
    fields: dict[str, Any] = {"revision": "rv0"}
    for name in _DECOMP_REQUIRED:
        fields[name] = tmp_path / name
    for name in _DECOMP_OPTIONAL:
        fields[name] = None
    fields.update(overrides)
    return DecompFiles(**fields)


def make_decomp_case(files_or_tmp: DecompFiles | Path, **parsed: Any) -> DecompCase:
    """Build a ``DecompCase`` with the given parsed readers pre-cached.

    *files_or_tmp* is either a ``DecompFiles`` or a tmp dir (then
    ``make_decomp_files`` builds one). Each ``parsed`` keyword sets the
    matching cached-property slot directly, so accessing e.g. ``case.dadger``
    returns the supplied object without parsing.
    """
    files = (
        files_or_tmp
        if isinstance(files_or_tmp, DecompFiles)
        else make_decomp_files(files_or_tmp)
    )
    case = DecompCase(files=files)
    for name, value in parsed.items():
        case.__dict__[name] = value
    return case


def fc_register_line(mnemonic: str, name: str) -> str:
    """One ``FC`` register line of ``dadger``, laid out as
    ``idecomp.decomp.modelos.dadger.FC`` reads it: identifier at columns 0:4,
    mnemonic at 4:10, file name from column 14."""
    return f"FC  {mnemonic:<6}    {name}"


def fc_register_lines(*records: tuple[str, str]) -> str:
    """Newline-terminated :func:`fc_register_line` lines for *records*, each a
    ``(mnemonic, name)`` pair."""
    return "".join(fc_register_line(*record) + "\n" for record in records)


def hydro_with_group(
    hydro_id: int,
    bus_id: int,
    *,
    name: str | None = None,
    min_generation_mw: float = 0.0,
    max_generation_mw: float = 50.0,
    min_turbined_m3s: float = 0.0,
    max_turbined_m3s: float = 100.0,
    **extra: Any,
) -> dict[str, Any]:
    """Build a ``hydros.json`` hydro dict for tests.

    Matches the shape every converter emits (via
    :func:`novomodelo_bridge.core.hydro_units.build_mirror_unit_group`): no
    top-level ``bus_id`` and a single seven-field mirror ``unit_groups``
    entry whose four bounds equal this dict's own ``generation`` envelope
    (novomodelo rule 41's mirror invariant).

    Use this wherever a test needs "some hydro on bus N" rather than a
    real converter output.

    Parameters
    ----------
    hydro_id:
        The Novomodelo hydro id, the deck's plant code.
    bus_id:
        The plant's bus id, written to ``unit_groups[0].bus_id``.
    name:
        The plant name. Defaults to ``f"HYDRO_{hydro_id}"``.
    min_generation_mw, max_generation_mw, min_turbined_m3s, max_turbined_m3s:
        The plant's generation envelope. Pass these where a test asserts
        specific bounds, so the mirror group tracks them.
    **extra:
        Any additional top-level keys a test needs (``reservoir``,
        ``outflow``, ``downstream_id``, etc.), merged in verbatim.
    """
    plant_name = name if name is not None else f"HYDRO_{hydro_id}"
    hydro: dict[str, Any] = {
        "id": hydro_id,
        "name": plant_name,
        "reservoir": {"min_storage_hm3": 0.0, "max_storage_hm3": 1000.0},
        "outflow": {"min_outflow_m3s": 0.0, "max_outflow_m3s": None},
        "generation": {
            "min_generation_mw": min_generation_mw,
            "max_generation_mw": max_generation_mw,
            "min_turbined_m3s": min_turbined_m3s,
            "max_turbined_m3s": max_turbined_m3s,
        },
        "unit_groups": [
            build_mirror_unit_group(
                name=plant_name,
                bus_id=bus_id,
                min_generation_mw=min_generation_mw,
                max_generation_mw=max_generation_mw,
                min_turbined_m3s=min_turbined_m3s,
                max_turbined_m3s=max_turbined_m3s,
            )
        ],
    }
    hydro.update(extra)
    return hydro


class _FakeDadger:
    """Return a preset DataFrame (or ``None``) for each register accessor.

    Shared across the decomp constraint-register and results-compare test
    modules; import with ``from tests.conftest import _FakeDadger``. The
    special-constraint accessors are explicit so the double satisfies
    ``ConstraintRegisters`` and ``RhaRegisters``; every other register resolves through
    ``__getattr__``.
    """

    def __init__(self, **frames: pd.DataFrame) -> None:
        self._frames = frames

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def accessor(df: bool = True) -> pd.DataFrame | None:
            return self._frames.get(name)

        return accessor

    def re(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("re")

    def fu(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("fu")

    def ft(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("ft")

    def fi(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("fi")

    def fe(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("fe")

    def lu(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("lu")

    def hq(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("hq")

    def lq(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("lq")

    def cq(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("cq")

    def hv(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("hv")

    def lv(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("lv")

    def cv(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("cv")

    def he(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("he")

    def cm(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("cm")

    def ha(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("ha")

    def la(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("la")

    def ca(self, df: bool = True) -> pd.DataFrame | None:
        return self._frames.get("ca")


def _fake_dataset(*, all_close: bool = False) -> ComparisonDataset:
    """A canonical two-stage, two-variable dataset for the ``compare decomp``
    CLI tests, judged at a 5% tolerance. ``generation_mw`` always matches;
    ``turbined_m3s`` is far (a 40% gap) unless *all_close* asks for a fully
    matching dataset instead."""
    tidy = pl.DataFrame(
        {
            "entity_type": ["hydro", "hydro", "hydro", "hydro"],
            "entity_id": [0, 0, 0, 0],
            "entity_name": ["A", "A", "A", "A"],
            "bus": [-1, -1, -1, -1],
            "stage": [0, 0, 1, 1],
            "block": [-1, -1, -1, -1],
            "variable": [
                "generation_mw",
                "generation_mw",
                "turbined_m3s",
                "turbined_m3s",
            ],
            "source": ["newave", "novomodelo", "newave", "novomodelo"],
            "value": [100.0, 100.0, 100.0, 100.0 if all_close else 60.0],
        },
        schema=TIDY_SCHEMA,
    )
    turbined_diff = 0.0 if all_close else 40.0
    turbined_smape = 0.0 if all_close else 0.5
    summary = pl.DataFrame(
        {
            "entity_type": ["hydro", "hydro"],
            "variable": ["generation_mw", "turbined_m3s"],
            "count": [1, 1],
            "gap": [0.0, turbined_diff / 100.0],
            "gap_excl_ties": [0.0, turbined_diff / 200.0],
            "band": ["close", "close" if all_close else "far"],
            "mean_abs_diff": [0.0, turbined_diff],
            "max_abs_diff": [0.0, turbined_diff],
            "mean_smape": [0.0, turbined_smape],
            "max_smape": [0.0, turbined_smape],
            "within_tol_rate": [1.0, 1.0 if all_close else 0.0],
            "correlation": [1.0, 0.9],
        },
        schema=SUMMARY_SCHEMA,
    )
    return ComparisonDataset(
        tidy=tidy,
        summary=summary,
        metadata={
            "tolerance": 0.05,
            "unmapped": {"hydro": [], "thermal": [86, 224], "bus": []},
        },
    )


def _empty_fake_dataset() -> ComparisonDataset:
    return ComparisonDataset(
        tidy=pl.DataFrame(schema=TIDY_SCHEMA),
        summary=pl.DataFrame(schema=SUMMARY_SCHEMA),
        metadata={
            "tolerance": 0.05,
            "unmapped": {"hydro": [], "thermal": [], "bus": []},
        },
    )


# ---------------------------------------------------------------------------
# Canned pipeline-mock payloads shared by the novomodelo schema-registry and
# newave pipeline tests (via ``_all_converter_patches``).
# ---------------------------------------------------------------------------

_FAKE_LOAD_FACTORS: dict = {"load_factors": []}
_FAKE_LINE_BOUNDS_TABLE = pa.table(
    {
        "line_id": pa.array([], type=pa.int32()),
        "stage_id": pa.array([], type=pa.int32()),
        "direct_mw": pa.array([], type=pa.float64()),
        "reverse_mw": pa.array([], type=pa.float64()),
        "block_id": pa.array([], type=pa.int32()),
    }
)
_FAKE_NCS: dict = {"non_controllable_sources": []}
_FAKE_NCS_FACTORS: dict = {"non_controllable_factors": []}
_FAKE_NCS_BOUNDS_TABLE = pa.table(
    {
        "ncs_id": pa.array([], type=pa.int32()),
        "stage_id": pa.array([], type=pa.int32()),
        "available_generation_mw": pa.array([], type=pa.float64()),
    }
)

_ARQUIVOS_DAT_CONTENT = """\
DADOS GERAIS                : dger.dat
DADOS DOS SUBSISTEMAS       : sistema.dat
CONFIGURACAO HIDRAULICA     : confhd.dat
ALTERACAO DADOS USINAS HIDRO: modif.dat
CONFIGURACAO TERMICA        : conft.dat
DADOS DAS USINAS TERMICAS   : term.dat
DADOS DAS CLASSES TERMICAS  : clast.dat
DADOS DE EXPANSAO HIDRAULICA: exph.dat
ARQUIVO DE EXPANSAO TERMICA : expt.dat
ARQUIVO DE PATAMARES MERCADO: patamar.dat
ARQUIVO DE CORTES DE BENDERS: cortes.dat
ARQUIVO DE CABECALHO CORTES : cortesh.dat
RELATORIO DE CONVERGENCIA   : pmo.dat
RELATORIO DE E. SINTETICAS  : parp.dat
RELATORIO DETALHADO FORWARD : forward.dat
ARQUIVO DE CABECALHO FORWARD: forwarh.dat
ARQUIVO DE S.HISTORICAS S.F.: shist.dat
ARQUIVO DE MANUT.PROG. UTE'S: manutt.dat
ARQUIVO P/DESPACHO HIDROTERM: newdesp.dat
ARQUIVO C/TEND. HIDROLOGICA : vazpast.dat
ARQUIVO C/DADOS DE ITAIPU   : itaipu.dat
ARQUIVO C/DEMAND S. BIDDING : bid.dat
ARQUIVO C/CARGAS ADICIONAIS : c_adic.dat
ARQUIVO C/FATORES DE PERDAS : loss.dat
ARQUIVO C/PATAMARES GTMIN   : gtminpat.dat
ARQUIVO ENSO 1              : elnino.dat
ARQUIVO ENSO 2              : ensoaux.dat
ARQUIVO DSVAGUA             : dsvagua.dat
ARQUIVO P/PENALID. POR DESV.: penalid.dat
ARQUIVO C.GUIA / PENAL.VMINT: curva.dat
ARQUIVO AGRUPAMENTO LIVRE   : agrint.dat
ARQUIVO DESP. ANTEC. GNL    : adterm.dat
ARQUIVO GER. HIDR. MIN      : ghmin.dat
ARQUIVO AVERSAO RISCO - SAR : sar.dat
ARQUIVO AVERSAO RISCO - CVAR: cvar.dat
DADOS DOS RESER.EQ.ENERGIA  : ree.dat
ARQUIVO RESTRICOES ELETRICAS: re.dat
ARQUIVO DE TECNOLOGIAS      : tecno.dat
DADOS DE ABERTURAS          : abertura.dat
ARQUIVO DE EMISSOES GEE     : gee.dat
ARQUIVO DE RESTRICAO DE GAS : clasgas.dat
ARQUIVO DE DADOS SIM. FINAL : simfinal.dat
ARQ. DE CORTES POS ESTUDO   : cortes-pos.dat
ARQ. DE CABECALHO CORTES POS: cortesh-pos.dat
ARQ. C/ VOLUME REF. SAZONAL : volref_saz.dat
"""

_REQUIRED_STUB_FILES = [
    "dger.dat",
    "confhd.dat",
    "conft.dat",
    "sistema.dat",
    "clast.dat",
    "term.dat",
    "ree.dat",
    "patamar.dat",
    "hidr.dat",
    "vazoes.dat",
]


def _make_fake_newave_dir(tmp_path: Path) -> Path:
    """Create a directory with caso.dat, arquivos.dat, and all required stub files."""
    newave_dir = tmp_path / "newave_case"
    newave_dir.mkdir()
    (newave_dir / "caso.dat").write_text("arquivos.dat\n", encoding="utf-8")
    (newave_dir / "arquivos.dat").write_text(_ARQUIVOS_DAT_CONTENT, encoding="utf-8")
    for filename in _REQUIRED_STUB_FILES:
        (newave_dir / filename).write_text("stub", encoding="utf-8")
    return newave_dir


_FAKE_HYDROS = {"$schema": "http://example", "hydros": [{"id": 0}, {"id": 1}]}
_FAKE_THERMALS = {"$schema": "http://example", "thermals": [{"id": 0}]}
_FAKE_BUSES = {"$schema": "http://example", "buses": [{"id": 0}, {"id": 1}, {"id": 2}]}
_FAKE_LINES = {"$schema": "http://example", "lines": [{"id": 0}]}
_FAKE_PENALTIES = {"bus": {}, "hydro": {}, "line": {}, "non_controllable_source": {}}
_FAKE_STAGES = {
    "$schema": "http://example",
    "policy_graph": {"type": "finite_horizon"},
    "stages": [{"id": i} for i in range(12)],
}
_FAKE_CONFIG = {
    "$schema": "http://example",
    "training": {
        "selection": {"method": "sampled", "forward_passes": 5},
        "stopping_rules": [],
    },
    "simulation": {
        "enabled": True,
        "selection": {"method": "sampled", "num_scenarios": 200},
    },
}
_FAKE_IC = {"storage": [], "filling_storage": []}
_FAKE_INFLOW_HISTORY_TABLE = pa.table(
    {
        "hydro_id": pa.array([0], type=pa.int32()),
        "start_date": pa.array([datetime.date(2020, 1, 1)], type=pa.date32()),
        "end_date": pa.array([datetime.date(2020, 2, 1)], type=pa.date32()),
        "value_m3s": pa.array([100.0], type=pa.float64()),
    }
)
_FAKE_GEOMETRY_TABLE = pa.table(
    {
        "hydro_id": pa.array([0], type=pa.int32()),
        "volume_hm3": pa.array([100.0], type=pa.float64()),
        "height_m": pa.array([300.0], type=pa.float64()),
        "area_km2": pa.array([10.0], type=pa.float64()),
    }
)
_FAKE_LOAD_TABLE = pa.table(
    {
        "bus_id": pa.array([0], type=pa.int32()),
        "stage_id": pa.array([0], type=pa.int32()),
        "mean_mw": pa.array([500.0], type=pa.float64()),
        "std_mw": pa.array([0.0], type=pa.float64()),
    }
)
_FAKE_HYDRO_ENERGY_PRODUCTIVITY_TABLE = pa.table(
    {
        "hydro_id": pa.array([0, 1], type=pa.int32()),
        "stage_id": pa.array([None, None], type=pa.int32()),
        "equivalent_productivity_mw_per_m3s": pa.array([0.5, 0.6], type=pa.float64()),
        "reference_outflow_m3s": pa.array([None, None], type=pa.float64()),
        "specific_productivity_mw_per_m3s_per_m": pa.array(
            [None, None], type=pa.float64()
        ),
    }
)


def _all_converter_patches(fake_id_map: MagicMock) -> list:
    """Return patch context managers for all converter functions.

    The parsed case is mocked at ``NewaveCase.from_directory``; its ``id_map``
    is the supplied ``fake_id_map`` (the pipeline reads ``case.id_map``).
    """
    fake_case = MagicMock()
    fake_case.id_map = fake_id_map
    fake_case.horizon.differs_from_deck = False
    return [
        patch(
            "novomodelo_bridge.newave.pipeline.NewaveCase.from_directory",
            return_value=fake_case,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.convert_hydros",
            return_value=_FAKE_HYDROS,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.thermal_conv.convert_thermals",
            return_value=_FAKE_THERMALS,
        ),
        patch("novomodelo_bridge.newave.pipeline.apply_start_dates"),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_buses",
            return_value=_FAKE_BUSES,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.mean_bus_load_mw",
            return_value={},
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.micropenalty_values",
            return_value=DEFAULT_MICRO_PENALTIES,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_lines",
            return_value=_FAKE_LINES,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_penalties",
            return_value=_FAKE_PENALTIES,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.temporal_conv.convert_stages",
            return_value=_FAKE_STAGES,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.temporal_conv.convert_config",
            return_value=_FAKE_CONFIG,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.temporal_conv.convert_history_years",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.ic_conv.convert_initial_conditions",
            return_value=_FAKE_IC,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.stochastic_conv.convert_load_stats",
            return_value=_FAKE_LOAD_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.inflow_windows.convert_recent_observation_windows",
            return_value=[],
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.inflow_windows.convert_inflow_history_windows",
            return_value=_FAKE_INFLOW_HISTORY_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.read_cadastro",
            return_value=MagicMock(),
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.fpha_reference_volumes",
            return_value={},
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.generate_hydro_geometry",
            return_value=_FAKE_GEOMETRY_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.constraints_conv.convert_vminop_constraints",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.constraints_conv.convert_electric_constraints",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.constraints_conv.convert_flow_constraints",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.constraints_conv.convert_agrint_constraints",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.stochastic_conv.convert_load_factors",
            return_value=_FAKE_LOAD_FACTORS,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_line_bounds",
            return_value=_FAKE_LINE_BOUNDS_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_non_controllable_sources",
            return_value=_FAKE_NCS,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_ncs_factors",
            return_value=_FAKE_NCS_FACTORS,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_ncs_stats",
            return_value=_FAKE_NCS_BOUNDS_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_bus_penalty_overrides",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.network_conv.convert_bus_deficit_overrides",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.convert_production_models",
            return_value={"production_models": []},
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.compute_prodt_sin_mean",
            return_value=1.0,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.compute_per_stage_prodt_sin_mean",
            return_value=[],
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.constraints_conv.compute_max_prodtacum_sin",
            return_value=1.0,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.convert_hydro_energy_productivity",
            return_value=_FAKE_HYDRO_ENERGY_PRODUCTIVITY_TABLE,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.thermal_conv.convert_thermal_bounds",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.convert_storage_bounds",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.hydro_conv.convert_per_stage_capacity_caps",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.pumping_conv.read_pumping_inputs",
            return_value=None,
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.pumping_conv.convert_pumping_stations",
            return_value={"$schema": "test", "pumping_stations": []},
        ),
        patch(
            "novomodelo_bridge.newave.pipeline.pumping_conv.convert_pumping_bounds",
            return_value=None,
        ),
    ]


#: One synthetic echo term: ``(constraint_id, constraint_name, stage_id,
#: block_id, variable, coefficient, bound_lower, bound_upper)``.
EchoTerm = tuple[int, str, int, int | None, str, float, float | None, float | None]


def generic_constraint_echo(
    terms: list[EchoTerm],
    *,
    flags: Mapping[int, tuple[bool, bool, bool]] | None = None,
) -> GenericConstraintEcho:
    """A synthetic echo, as novomodelo writes ``generic_constraints/rows.parquet``
    and ``terms.parquet``.

    The ``variable`` text follows novomodelo's rendering (``kind(id=N, block=all)``);
    ``variable_kind`` is its prefix, the entity, block and bus ids its ``id=``,
    ``block=`` and ``bus=`` numbers, and ``term_index`` its position within the
    ``(constraint, stage, block)`` row, whose bounds are its first term's.
    *flags* maps a constraint id to its rows' ``(lower_per_solve,
    upper_per_solve, has_active_when)``, all false by default.
    """

    def label_id(label: str, key: str) -> int | None:
        found = re.search(rf"\b{key}=(\d+)", label)
        return int(found.group(1)) if found else None

    positions: dict[tuple[int, int, int | None], int] = {}
    rows: dict[tuple[int, int, int | None], tuple[str, float | None, float | None]] = {}
    term_index: list[int] = []
    for cid, name, stage, block, _variable, _coefficient, lower, upper in terms:
        key = (cid, stage, block)
        term_index.append(positions.get(key, 0))
        positions[key] = term_index[-1] + 1
        rows.setdefault(key, (name, lower, upper))
    keys = list(rows)
    row_flags = [(flags or {}).get(key[0], (False, False, False)) for key in keys]
    row_frame = pl.DataFrame(
        {
            "stage_id": [k[1] for k in keys],
            "block_id": [k[2] for k in keys],
            "constraint_id": [k[0] for k in keys],
            "constraint_name": [rows[k][0] for k in keys],
            "bound_lower": [rows[k][1] for k in keys],
            "bound_upper": [rows[k][2] for k in keys],
            "derived_shape": ["floor"] * len(keys),
            "slack_enabled": [True] * len(keys),
            "slack_penalty": [1.0] * len(keys),
            "slack_penalty_basis": ["per_unit"] * len(keys),
            "lower_per_solve": [f[0] for f in row_flags],
            "upper_per_solve": [f[1] for f in row_flags],
            "has_active_when": [f[2] for f in row_flags],
        },
        schema={
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "constraint_id": pl.Int32,
            "constraint_name": pl.String,
            "bound_lower": pl.Float64,
            "bound_upper": pl.Float64,
            "derived_shape": pl.String,
            "slack_enabled": pl.Boolean,
            "slack_penalty": pl.Float64,
            "slack_penalty_basis": pl.String,
            "lower_per_solve": pl.Boolean,
            "upper_per_solve": pl.Boolean,
            "has_active_when": pl.Boolean,
        },
    )
    term_frame = pl.DataFrame(
        {
            "stage_id": [t[2] for t in terms],
            "block_id": [t[3] for t in terms],
            "constraint_id": [t[0] for t in terms],
            "term_index": term_index,
            "variable_kind": [t[4].split("(")[0] for t in terms],
            "variable": [t[4] for t in terms],
            "variable_entity_id": [label_id(t[4], "id") for t in terms],
            "variable_block_id": [label_id(t[4], "block") for t in terms],
            "variable_bus_id": [label_id(t[4], "bus") for t in terms],
            "coefficient": [t[5] for t in terms],
        },
        schema={
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "constraint_id": pl.Int32,
            "term_index": pl.Int32,
            "variable_kind": pl.String,
            "variable": pl.String,
            "variable_entity_id": pl.Int32,
            "variable_block_id": pl.Int32,
            "variable_bus_id": pl.Int32,
            "coefficient": pl.Float64,
        },
    )
    return GenericConstraintEcho(row_frame, term_frame)


def write_generic_constraint_echo(
    output_dir: Path,
    terms: list[EchoTerm],
    *,
    flags: Mapping[int, tuple[bool, bool, bool]] | None = None,
) -> None:
    """Write :func:`generic_constraint_echo` under *output_dir*'s
    ``generic_constraints/``."""
    echo = generic_constraint_echo(terms, flags=flags)
    directory = output_dir / "generic_constraints"
    directory.mkdir(parents=True, exist_ok=True)
    echo.rows.write_parquet(directory / "rows.parquet")
    echo.terms.write_parquet(directory / "terms.parquet")
