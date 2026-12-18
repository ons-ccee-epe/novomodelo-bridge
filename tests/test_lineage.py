"""Gates for the data-map pages (``docs/<track>-data-map.md``).

The pages are rendered from ``docs/lineage/<track>.toml``. Four things keep
that TOML true: it validates against the files dataclasses and the idecomp
register set; the committed page equals a fresh render; every leaf field a
real conversion of a mini deck or of a registered overlay deck emits has an
entry, and every entry names a field the mini deck emits; and every deck file
or register the pipeline's code reads for an output is listed in that output's
``reads``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import textwrap
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.novomodelo.boundary_conditions import (
    BoundaryFiles,
    plant_keyed_boundary,
)
from scripts.lineage import model, render, trace
from tests.conftest import LINEAGE_OVERLAYS

_TRACKS = model.TRACKS

_PINNED_TRACED_OUTPUTS: dict[str, frozenset[str]] = {
    "newave": frozenset(
        {
            "boundary_conditions.json",
            "config.json",
            "constraints/line_bounds.parquet",
            "constraints/penalty_overrides_bus.parquet",
            "constraints/penalty_overrides_bus_deficit.parquet",
            "penalties.json",
            "scenarios/inflow_history.parquet",
            "scenarios/non_controllable_factors.json",
            "scenarios/non_controllable_stats.parquet",
            "stages.json",
            "system/buses.json",
            "system/lines.json",
            "system/load_block_factors.parquet",
            "system/load_series.parquet",
            "system/loads.json",
            "system/non_controllable_sources.json",
            "system/pumping_stations.json",
            "system/thermals.json",
        }
    ),
    "decomp": frozenset(
        {
            "boundary_conditions.json",
            "config.json",
            "constraints/penalty_overrides_bus_deficit.parquet",
            "penalties.json",
            "scenarios/external_inflow_scenarios.parquet",
            "scenarios/external_ncs_scenarios.parquet",
            "scenarios/inflow_seasonal_stats.parquet",
            "scenarios/non_controllable_factors.json",
            "scenarios/non_controllable_stats.parquet",
            "stages.json",
            "system/buses.json",
            "system/energy_contracts.json",
            "system/load_block_factors.parquet",
            "system/load_series.parquet",
            "system/loads.json",
            "system/non_controllable_sources.json",
            "system/pumping_stations.json",
            "system/tailrace_curves.parquet",
        }
    ),
}


def _leaf_paths(obj: object, prefix: str = "") -> set[str]:
    if isinstance(obj, dict):
        out: set[str] = set()
        for key, value in obj.items():
            if key == "$schema":
                continue
            out |= _leaf_paths(value, f"{prefix}.{key}" if prefix else key)
        return out
    if isinstance(obj, list):
        if not obj:
            return {prefix}
        out = set()
        for value in obj:
            out |= _leaf_paths(value, prefix + "[]")
        return out
    return {prefix}


@pytest.fixture(scope="session")
def converted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[Path]]:
    """Per track, its mini deck converted and then each registered overlay deck
    (`LINEAGE_OVERLAYS`), once per session (the boundary import is a CLI step, so
    none runs here)."""
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case
    from novomodelo_bridge.newave.pipeline import convert_newave_case

    convert = {
        "newave": convert_newave_case,
        "decomp": partial(convert_decomp_case, force=True),
    }
    decks = Path(__file__).parent / "decks"
    out: dict[str, list[Path]] = {}
    for track in _TRACKS:
        sources = [
            decks / f"{track}_mini",
            *(
                build(tmp_path_factory.mktemp(f"lineage_{track}_deck") / "deck")
                for build in LINEAGE_OVERLAYS[track]
            ),
        ]
        out[track] = []
        for source in sources:
            case_dir = tmp_path_factory.mktemp(f"lineage_{track}")
            convert[track](source, case_dir)
            out[track].append(case_dir)
    return out


@pytest.mark.parametrize("track", _TRACKS)
def test_label_table_matches_files_dataclass(track: str) -> None:
    assert model.label_table_matches_files_dataclass(track) == []


@pytest.mark.parametrize("track", _TRACKS)
def test_lineage_validates(track: str) -> None:
    lineage = model.load(track)
    assert model.validate(lineage) == []


@pytest.mark.parametrize("track", _TRACKS)
def test_data_map_page_is_fresh(track: str) -> None:
    page = render.page_path(track)
    assert page.is_file(), f"{page} missing; run scripts/gen-lineage-docs.py"
    assert page.read_text(encoding="utf-8") == render.render(model.load(track)), (
        f"{page.name} is stale; run scripts/gen-lineage-docs.py"
    )


def _emitted(case_dir: Path) -> dict[str, set[str]]:
    emitted: dict[str, set[str]] = {}
    for path in sorted(case_dir.rglob("*")):
        if path.is_dir() or path.name == "conversion_manifest.json":
            continue
        rel = path.relative_to(case_dir).as_posix()
        if path.suffix == ".json":
            emitted[rel] = _leaf_paths(json.loads(path.read_text(encoding="utf-8")))
        elif path.suffix == ".parquet":
            emitted[rel] = set(pq.read_schema(path).names)
    return emitted


@pytest.mark.parametrize("track", _TRACKS)
def test_every_emitted_field_is_documented(
    track: str, converted: dict[str, list[Path]]
) -> None:
    lineage = model.load(track)
    documented = {out.path: out for out in lineage.outputs}
    problems: list[str] = []
    per_deck = [_emitted(case_dir) for case_dir in converted[track]]
    # The mini deck alone answers "is it still written": the union would let an
    # overlay hide a file or field the mini deck stopped writing.
    mini = per_deck[0]
    emitted: dict[str, set[str]] = {}
    for found in per_deck:
        for rel, fields in found.items():
            emitted.setdefault(rel, set()).update(fields)
    for rel in sorted(emitted):
        if rel not in documented:
            problems.append(f"{rel}: emitted but has no [[output]] entry")
    for out in lineage.outputs:
        if out.kind == "checkpoint":
            continue
        listed = {f.path for f in out.fields}
        for missing in sorted(emitted.get(out.path, set()) - listed):
            problems.append(f"{out.path}: emitted field {missing!r} is undocumented")
        if out.path not in mini:
            if not out.conditional:
                problems.append(
                    f"{out.path}: documented as always written but not emitted"
                )
            continue
        for extra in sorted(listed - mini[out.path]):
            field = next(f for f in out.fields if f.path == extra)
            if not field.when:
                problems.append(
                    f"{out.path}: documented field {extra!r} is not emitted "
                    "(add `when` if it is conditional)"
                )
    assert problems == []


@pytest.mark.parametrize("track", _TRACKS)
def test_code_reads_are_documented(track: str) -> None:
    """documented ⊇ traced, per output; and no file or whole register the code
    reads is listed as `unread`."""
    lineage = model.load(track)
    traced = trace.trace(track)
    assert traced, "the tracer attributed no output; its pipeline walk is broken"
    documented = {out.path: {ref.token for ref in out.reads} for out in lineage.outputs}
    for path in trace.write_sites(track):
        assert path in documented, f"pipeline writes {path} but it is undocumented"
    problems: list[str] = []
    all_tokens: set[tuple[str, str | None]] = set()
    for path, tokens in traced.items():
        reads = documented[path]
        files_read = {t[0] for t in reads}
        all_tokens |= tokens
        for token in sorted(tokens, key=str):
            covered = token in reads or (token[1] is None and token[0] in files_read)
            if not covered:
                problems.append(f"{path}: code reads {token}, lineage does not list it")
    unread_files = {s.file for s in lineage.sources if s.status == "unread"}
    unread_items = {
        (s.file, it.register)
        for s in lineage.sources
        for it in s.items
        if it.status == "unread" and it.register and not it.item
    }
    for token in sorted(all_tokens, key=str):
        if token[0] in unread_files:
            problems.append(f"{token[0]} is listed as unread but the code reads it")
        if token in unread_items:
            problems.append(
                f"register {token} is listed as unread but the code reads it"
            )
    assert problems == []


@pytest.mark.parametrize("track", _TRACKS)
def test_the_trace_reaches_the_pinned_outputs(track: str) -> None:
    """The code-read gate checks only what the trace reaches, so a pipeline
    change that hides an output from it fails here instead of passing silently."""
    assert _PINNED_TRACED_OUTPUTS[track] <= set(trace.trace(track))


def test_only_frozen_dataclass_fields_are_traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write of ``<param>.<field>`` is followed through the constructor of a
    frozen dataclass only: not a tuple-unpacked field, not a mutable dataclass."""
    package = tmp_path / "novomodelo_bridge" / "newave"
    package.mkdir(parents=True)
    (package / "conv.py").write_text(
        textwrap.dedent(
            """\
            def build(case):
                return case.sistema


            def pair(case):
                return case.dger, case.patamar
            """
        ),
        encoding="utf-8",
    )
    (package / "pipeline.py").write_text(
        textwrap.dedent(
            """\
            from dataclasses import dataclass

            from novomodelo_bridge.newave import conv


            @dataclass(frozen=True)
            class _Built:
                table: object
                other: object


            def _build(case) -> _Built:
                table = conv.build(case)
                first, second = conv.pair(case)
                return _Built(table=table, other=first)


            @dataclass
            class _Open:
                table: object


            def _build_open(case) -> _Open:
                opened = conv.build(case)
                return _Open(table=opened)


            def _write(writer, built: _Built, open_: _Open) -> None:
                writer.write_parquet("a.parquet", built.table)
                writer.write_parquet("b.parquet", built.other)
                writer.write_parquet("c.parquet", open_.table)
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(trace, "SRC", tmp_path / "novomodelo_bridge")
    assert trace.trace("newave") == {"a.parquet": {("sistema", None)}}


def _trace_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conv: str, pipeline: str
) -> dict[str, set[trace.Token]]:
    """``trace.trace("newave")`` over a synthetic ``conv.py`` and ``pipeline.py``."""
    package = tmp_path / "novomodelo_bridge" / "newave"
    package.mkdir(parents=True)
    (package / "conv.py").write_text(textwrap.dedent(conv), encoding="utf-8")
    (package / "pipeline.py").write_text(textwrap.dedent(pipeline), encoding="utf-8")
    monkeypatch.setattr(trace, "SRC", tmp_path / "novomodelo_bridge")
    return trace.trace("newave")


def test_a_frozen_dataclass_field_is_followed_inside_a_larger_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``<param>.<field>`` is followed wherever it sits in a written value, under
    the same limits as a whole-value write; the bare parameter contributes
    nothing, even when another function assigns a name equal to it."""
    traced = _trace_synthetic(
        tmp_path,
        monkeypatch,
        """\
        def build(case):
            return case.sistema


        def pair(case):
            return case.dger, case.patamar


        def wrap(value, case):
            return case.conft


        def stray(case):
            return case.hidr
        """,
        """\
        from dataclasses import dataclass

        from novomodelo_bridge.newave import conv


        @dataclass(frozen=True)
        class _Built:
            table: object
            other: object


        def _build(case) -> _Built:
            first, second = conv.pair(case)
            return _Built(table=conv.build(case), other=first)


        @dataclass
        class _Open:
            table: object


        def _build_open(case) -> _Open:
            return _Open(table=conv.build(case))


        def _stray(case) -> None:
            built = conv.stray(case)


        def _write(writer, case, built: _Built, open_: _Open) -> None:
            writer.write_parquet("nested.parquet", conv.wrap(built.table, case))
            writer.write_parquet("unpacked.parquet", conv.wrap(built.other, case))
            writer.write_parquet("open.parquet", conv.wrap(open_.table, case))
        """,
    )
    assert traced == {
        "nested.parquet": {("sistema", None), ("conft", None)},
        "open.parquet": {("conft", None)},
    }


def test_a_tuple_unpack_is_followed_by_position_into_a_pipeline_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name unpacked from a pipeline-module function whose only return is a tuple
    literal of the same length takes its own position's flow, not its siblings';
    any other unpack stays untraced."""
    traced = _trace_synthetic(
        tmp_path,
        monkeypatch,
        """\
        def build(case):
            return case.sistema


        def other(case):
            return case.dger


        def pair(case):
            return case.patamar, case.conft
        """,
        """\
        from novomodelo_bridge.newave import conv


        def _pair(case):
            table = conv.build(case)
            side = conv.other(case)
            return table, side


        def _triple(case):
            return conv.build(case), conv.other(case), conv.build(case)


        def _branching(case, flag):
            if flag:
                return conv.build(case), conv.other(case)
            return conv.other(case), conv.build(case)


        def _starred(case):
            rest = [conv.other(case)]
            return conv.build(case), *rest


        def _write(writer, case, flag) -> None:
            table, side = _pair(case)
            writer.write_parquet("table.parquet", table)
            writer.write_parquet("side.parquet", side)
            wide, narrow = _triple(case)
            writer.write_parquet("wide.parquet", wide)
            left, right = _branching(case, flag)
            writer.write_parquet("left.parquet", left)
            head, tail = _starred(case)
            writer.write_parquet("head.parquet", head)
            foreign, sibling = conv.pair(case)
            writer.write_parquet("foreign.parquet", foreign)
        """,
    )
    assert traced == {
        "table.parquet": {("sistema", None)},
        "side.parquet": {("dger", None)},
    }


def test_plant_keyed_boundary_fields_follow_only_the_arguments_that_feed_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each field of the result takes the flow of its feeding arguments only, read
    from the call or from a name assigned from it; the whole result and any other
    function's result are not covered."""
    traced = _trace_synthetic(
        tmp_path,
        monkeypatch,
        """\
        def initial(case):
            return case.dger


        def calendar(case):
            return case.patamar


        def stage_list(case):
            return case.sistema


        def extra(case):
            return case.hidr


        def mix(first, second, third, case):
            return case.conft
        """,
        """\
        from novomodelo_bridge.newave import conv
        from novomodelo_bridge.novomodelo.boundary_conditions import plant_keyed_boundary


        def _write(writer, case, parts) -> None:
            initial = conv.initial(case)
            post_study = conv.calendar(case)
            stages = conv.stage_list(case)
            boundary = plant_keyed_boundary(initial, post_study, stages)
            writer.write_json("named_bc.json", boundary.boundary_conditions)
            writer.write_json("named_stages.json", boundary.stages)
            writer.write_json("whole.json", boundary)
            writer.write_json(
                "called_bc.json",
                plant_keyed_boundary(initial, post_study, stages).boundary_conditions,
            )
            writer.write_json(
                "keyword_bc.json",
                plant_keyed_boundary(
                    stages=stages, post_study=None, initial_conditions=initial
                ).boundary_conditions,
            )
            writer.write_json(
                "nested.json",
                {
                    "stages": plant_keyed_boundary(initial, post_study, stages).stages,
                    "extra": conv.extra(case),
                },
            )
            writer.write_json(
                "starred.json",
                plant_keyed_boundary(*parts, stages).boundary_conditions,
            )
            writer.write_json(
                "other.json", conv.mix(initial, post_study, stages, case).stages
            )
        """,
    )
    assert traced == {
        "named_bc.json": {("dger", None), ("patamar", None)},
        "named_stages.json": {("sistema", None)},
        "called_bc.json": {("dger", None), ("patamar", None)},
        "keyword_bc.json": {("dger", None)},
        "nested.json": {("sistema", None), ("hidr", None)},
        "other.json": {
            ("conft", None),
            ("dger", None),
            ("patamar", None),
            ("sistema", None),
        },
    }


def test_the_boundary_feeds_match_plant_keyed_boundary() -> None:
    """The tracer's mapping is keyed by the function's parameters and covers
    exactly the fields it returns, so a signature or result change fails here."""
    assert list(trace._BOUNDARY_FEEDS) == list(
        inspect.signature(plant_keyed_boundary).parameters
    )
    assert trace._BOUNDARY_FIELDS == {f.name for f in dataclasses.fields(BoundaryFiles)}
    assert trace._BOUNDARY_FUNCTION == (
        f"{plant_keyed_boundary.__module__}.{plant_keyed_boundary.__qualname__}"
    )
