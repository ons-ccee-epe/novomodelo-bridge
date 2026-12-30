"""Network-tab tests for ``comparators.decomp.results``.

Covers the DECOMP interchange side, the line result comparisons and the values
of the lines only one side has, and the Network tab's ``build_decomp_dataset``
rows.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    CodedEntity,
    LineAlignment,
    LineEnds,
    align_by_code,
    align_lines,
)
from novomodelo_bridge.comparators.decomp.results import (
    _AlignedDecompFrames,
    _interc_side,
    _line_result_comparisons,
    build_decomp_dataset,
)
from novomodelo_bridge.comparators.model import SideValue
from novomodelo_bridge.comparators.report_builder import build_comparison_report
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.decomp.id_map import DecompIdMap
from tests.comparators.conftest import (
    _aligned_fixture,
    _patch_aligned_frames,
    _patch_shared_case,
)


def _decomp_id_map_three_subsystems() -> DecompIdMap:
    """SE, S and NE keep their subsystem codes 1, 2 and 3 as bus ids, plus the
    converter-created transhipment bus at id 6."""
    return DecompIdMap(bus_codes=(1, 2, 3), bus_names=("SE", "S", "NE"))


def _line_entry(
    line_id: int,
    source_bus_id: int,
    target_bus_id: int,
    *,
    name: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": line_id,
        "source_bus_id": source_bus_id,
        "target_bus_id": target_bus_id,
        "capacity": {"direct_mw": 1000.0, "reverse_mw": 1000.0},
    }
    if name is not None:
        entry["name"] = name
    return entry


def _write_lines_json(case_dir: Path, lines: list[dict[str, Any]]) -> Path:
    """Write ``system/lines.json`` under *case_dir* and return the Novomodelo
    output dir (``case_dir/output``) that ``case_dir_for`` resolves back to
    *case_dir* from."""
    system_dir = case_dir / "system"
    system_dir.mkdir(parents=True, exist_ok=True)
    (system_dir / "lines.json").write_text(
        json.dumps({"lines": lines}), encoding="utf-8"
    )
    output_dir = case_dir / "output"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def _write_line_bounds_parquet(case_dir: Path, rows: list[dict[str, Any]]) -> None:
    """Write ``constraints/line_bounds.parquet`` under *case_dir* -- the
    Network tab's per-stage capacity source (see
    ``decomp/network.py::convert_lines``'s own ``_LINE_BOUNDS_SCHEMA``)."""
    constraints_dir = case_dir / "constraints"
    constraints_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(constraints_dir / "line_bounds.parquet")


_BUSES = align_by_code(
    "bus",
    [CodedEntity(1, "SE"), CodedEntity(2, "S"), CodedEntity(3, "NE")],
    [CodedEntity(1, "SE"), CodedEntity(2, "S"), CodedEntity(3, "NE")],
)


def _deck(code: int, source: int, target: int, name: str = "") -> LineEnds:
    return LineEnds(code, name or f"{source}-{target}", source, target)


def _lines(deck: list[LineEnds], case: list[LineEnds] | None = None) -> LineAlignment:
    return align_lines(deck, deck if case is None else case, _BUSES)


def _aligned_with_lines(lines: LineAlignment) -> _AlignedDecompFrames:
    aligned = _aligned_fixture()
    return dataclasses.replace(
        aligned, alignment=dataclasses.replace(aligned.alignment, lines=lines)
    )


#: The names ``dec_oper_interc`` prints beside each code of
#: :func:`_decomp_id_map_three_subsystems`, and the code-less transhipment node.
_INTERC_NAMES = {1: "SE", 2: "S", 3: "NE", None: "IV"}


def _dec_oper_interc_frame(
    *, de: int | None, para: int | None, origem_mw: float, perdas_mw: float = 5.0
) -> pl.DataFrame:
    """One corridor, one stage, one node -- the patamar-null aggregate row
    ``_interc_side`` reads via ``_stage_rows``. A ``None`` endpoint is the
    transhipment node, which ``dec_oper_interc`` names without a code."""
    return pl.DataFrame(
        {
            "estagio": [1],
            "no": [1],
            "cenario": [1],
            "patamar": [None],
            "codigo_submercado_de": [de],
            "nome_submercado_de": [_INTERC_NAMES[de]],
            "codigo_submercado_para": [para],
            "nome_submercado_para": [_INTERC_NAMES[para]],
            "intercambio_origem_MW": [origem_mw],
            "intercambio_destino_MW": [origem_mw - perdas_mw],
            "perdas_MW": [perdas_mw],
        },
        schema_overrides={
            "codigo_submercado_de": pl.Int64,
            "codigo_submercado_para": pl.Int64,
        },
    )


class TestIntercSide:
    """``_interc_side`` -- DECOMP's net flow per (deck line, stage), plus the
    unresolved-corridor report."""

    def _patch_interc(
        self, monkeypatch: pytest.MonkeyPatch, frame: pl.DataFrame
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_interc",
            lambda *_args, **_kwargs: frame,
        )

    def test_direct_line_corridor_reproduces_a_positive_flow(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch_interc(
            monkeypatch, _dec_oper_interc_frame(de=1, para=2, origem_mw=250.0)
        )

        flows, unresolved = _interc_side(tmp_path, [_deck(0, 1, 2)], id_map)

        assert unresolved == []
        assert flows == {(0, 0): 250.0}

    def test_corridors_to_the_code_less_transhipment_node_resolve_by_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """DECOMP reports the corridors through the Itaipu 60 Hz ``IV`` node
        with a null code; each lands on its own transhipment line."""
        id_map = _decomp_id_map_three_subsystems()
        transhipment = id_map.transhipment_bus_id
        self._patch_interc(
            monkeypatch,
            pl.concat(
                [
                    _dec_oper_interc_frame(de=1, para=None, origem_mw=180.0),
                    _dec_oper_interc_frame(de=None, para=2, origem_mw=150.0),
                ]
            ),
        )

        flows, unresolved = _interc_side(
            tmp_path,
            [_deck(0, 1, transhipment), _deck(1, transhipment, 2)],
            id_map,
        )

        assert unresolved == []
        assert flows == {(0, 0): 180.0, (1, 0): 150.0}

    def test_unresolved_corridor_is_reported_and_excluded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        # NE (code 3, bus id 3) has no deck line at all.
        self._patch_interc(
            monkeypatch, _dec_oper_interc_frame(de=1, para=3, origem_mw=90.0)
        )

        flows, unresolved = _interc_side(tmp_path, [_deck(0, 1, 2)], id_map)

        assert flows == {}
        assert unresolved == [(1, 3)]

    def test_reverse_declared_line_flips_the_sign(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch_interc(
            monkeypatch, _dec_oper_interc_frame(de=1, para=2, origem_mw=100.0)
        )

        flows, unresolved = _interc_side(tmp_path, [_deck(0, 2, 1)], id_map)

        assert unresolved == []
        assert flows == {(0, 0): -100.0}

    def test_losses_are_read_but_not_subtracted_from_the_net_flow(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The net flow is the origin-side reading, matching a lossless
        novomodelo line -- not ``intercambio_origem_MW - perdas_MW``."""
        id_map = _decomp_id_map_three_subsystems()
        self._patch_interc(
            monkeypatch,
            _dec_oper_interc_frame(de=1, para=2, origem_mw=200.0, perdas_mw=12.0),
        )

        flows, _unresolved = _interc_side(tmp_path, [_deck(0, 1, 2)], id_map)

        assert flows == {(0, 0): 200.0}

    def test_a_code_less_endpoint_with_an_unknown_name_is_unresolved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A null code whose name is no bus's is reported with the ``-1``
        stand-in, never raised."""
        id_map = _decomp_id_map_three_subsystems()
        frame = _dec_oper_interc_frame(de=None, para=2, origem_mw=50.0).with_columns(
            pl.lit("XX").alias("nome_submercado_de")
        )
        self._patch_interc(monkeypatch, frame)

        flows, unresolved = _interc_side(tmp_path, [_deck(0, 1, 2)], id_map)

        assert flows == {}
        assert unresolved == [(-1, 2)]

    def test_both_directions_of_one_interface_net_to_a_single_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The source model reports every physical interface as two corridors,
        one per direction; they net to one value per line and stage."""
        id_map = _decomp_id_map_three_subsystems()
        frame = pl.concat(
            [
                _dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
                _dec_oper_interc_frame(de=2, para=1, origem_mw=90.0),
            ]
        )
        self._patch_interc(monkeypatch, frame)

        flows, unresolved = _interc_side(tmp_path, [_deck(0, 1, 2)], id_map)

        assert unresolved == []
        assert flows == {(0, 0): 160.0}


class TestLineResultComparisons:
    """Line ``ResultComparison`` rows of the paired lines, and the values of the
    lines only one side has."""

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        interc: pl.DataFrame,
        case_flows: dict[int, float],
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_interc",
            lambda *_args, **_kwargs: interc,
        )
        frame = pl.DataFrame(
            {
                "entity_id": list(case_flows),
                "stage_id": [0] * len(case_flows),
                "net_flow_mw": list(case_flows.values()),
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_line_means",
            lambda *_args, **_kwargs: frame,
        )

    @pytest.mark.parametrize(
        ("error", "code", "title"),
        [
            (
                FileNotFoundError("dec_oper_interc.csv not found"),
                "report-file-missing",
                "dec_oper_interc.csv not found",
            ),
            (
                ValueError("dec_oper_interc.csv parsed empty"),
                "report-file-unreadable",
                "dec_oper_interc.csv could not be read",
            ),
        ],
    )
    def test_an_unusable_interchange_table_keeps_only_the_case_only_lines(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: Exception,
        code: str,
        title: str,
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch(monkeypatch, interc=pl.DataFrame(), case_flows={0: 240.0, 4: 12.0})

        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise error

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_interc", _boom
        )
        lines = _lines([_deck(0, 1, 2)], [_deck(0, 1, 2), _deck(4, 2, 3, "S-NE")])

        with dx.collect() as collected:
            results, lone, unresolved = _line_result_comparisons(
                tmp_path, tmp_path, id_map, lines
            )

        assert results == []
        assert unresolved == []
        assert lone == [SideValue("line", 4, "S-NE", 0, "net_flow_mw", COMPARED, 12.0)]
        assert [(d.code, d.title) for d in collected] == [(code, title)]

    def test_joins_source_and_novomodelo_into_result_comparison_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch(
            monkeypatch,
            interc=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            case_flows={0: 240.0},
        )

        results, lone, unresolved = _line_result_comparisons(
            tmp_path, tmp_path, id_map, _lines([_deck(0, 1, 2, "SE-S")])
        )

        assert unresolved == []
        assert lone == []
        [row] = results
        assert row.entity_type == "line"
        assert row.entity_name == "SE-S"
        assert row.novomodelo_id == 0
        assert row.stage == 0
        assert row.variable == "net_flow_mw"
        assert row.newave_value == 250.0
        assert row.novomodelo_value == 240.0
        # A line joins two subsystems, so no single source code covers it.
        assert row.newave_code == 0

    def test_a_case_line_declared_the_other_way_compares_in_its_direction(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch(
            monkeypatch,
            interc=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            case_flows={3: -240.0},
        )
        lines = _lines([_deck(0, 1, 2)], [_deck(3, 2, 1)])

        results, lone, _unresolved = _line_result_comparisons(
            tmp_path, tmp_path, id_map, lines
        )

        assert lone == []
        [row] = results
        assert (row.novomodelo_id, row.newave_value, row.novomodelo_value) == (
            3,
            -250.0,
            -240.0,
        )

    def test_a_line_only_one_side_has_keeps_its_own_flow_under_its_own_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch(
            monkeypatch,
            interc=pl.concat(
                [
                    _dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
                    _dec_oper_interc_frame(de=1, para=3, origem_mw=90.0),
                ]
            ),
            case_flows={0: 240.0, 1: 70.0},
        )
        # The deck's line 1 (SE-NE) and the case's line 1 (S-NE) share an id.
        lines = _lines(
            [_deck(0, 1, 2), _deck(1, 1, 3, "SE-NE")],
            [_deck(0, 1, 2), _deck(1, 2, 3, "S-NE")],
        )

        results, lone, unresolved = _line_result_comparisons(
            tmp_path, tmp_path, id_map, lines
        )

        assert unresolved == []
        assert [row.novomodelo_id for row in results] == [0]
        assert sorted(lone, key=lambda value: value.side) == [
            SideValue("line", 1, "S-NE", 0, "net_flow_mw", COMPARED, 70.0),
            SideValue("line", 2, "SE-NE", 0, "net_flow_mw", REFERENCE, 90.0),
        ]

    def test_a_corridor_no_deck_line_joins_is_unresolved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = _decomp_id_map_three_subsystems()
        self._patch(
            monkeypatch,
            interc=_dec_oper_interc_frame(de=1, para=3, origem_mw=90.0),
            case_flows={},
        )

        results, lone, unresolved = _line_result_comparisons(
            tmp_path, tmp_path, id_map, _lines([_deck(0, 1, 2)])
        )

        assert (results, lone) == ([], [])
        assert unresolved == [[1, 3]]


def _aligned_se_s_line() -> _AlignedDecompFrames:
    return _aligned_with_lines(_lines([_deck(0, 1, 2, "SE-S")]))


def _patch_network(
    monkeypatch: pytest.MonkeyPatch,
    *,
    id_map: DecompIdMap,
    interc_frame: pl.DataFrame,
    novomodelo_line_means: pl.DataFrame,
    novomodelo_line_pct: pl.DataFrame | None = None,
) -> None:
    """Stub the line seam: the deck's id map, its interchange
    table, and Novomodelo's own per-line simulation output -- mirroring
    ``_patch_aligned_frames``'s "patch at the seam" convention."""
    _patch_shared_case(monkeypatch, id_map=id_map)
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.read_dec_oper_interc",
        lambda *_args, **_kwargs: interc_frame,
    )
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.novomodelo_readers.read_novomodelo_line_means",
        lambda *_args, **_kwargs: novomodelo_line_means,
    )
    if novomodelo_line_pct is not None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_line_percentiles",
            lambda *_args, **_kwargs: novomodelo_line_pct,
        )


class TestBuildDecompDatasetNetwork:
    """Line rows + Network tab metadata in
    ``build_decomp_dataset``, on top of the ``_aligned_fixture``."""

    def _case_dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        """A deck dir and a converted-case ``output/`` dir, isolated under
        *tmp_path* -- unlike ``build_decomp_dataset(tmp_path, tmp_path)``,
        ``case_dir_for(novomodelo_output_dir)`` must resolve to a real directory
        this test controls, since ``read_novomodelo_network_lines`` reads
        ``system/``/``constraints/`` from it."""
        case_dir = tmp_path / "case"
        output_dir = _write_lines_json(case_dir, [_line_entry(0, 1, 2, name="SE-S")])
        _write_line_bounds_parquet(
            case_dir,
            [
                {
                    "line_id": 0,
                    "stage_id": 0,
                    "block_id": None,
                    "direct_mw": 1200.0,
                    "reverse_mw": 800.0,
                }
            ],
        )
        return tmp_path / "deck", output_dir

    def test_line_rows_and_summary_present_with_expected_sources(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        line_rows = dataset.tidy.filter(pl.col("entity_type") == "line")
        assert not line_rows.is_empty()
        assert set(line_rows["variable"].unique().to_list()) == {"net_flow_mw"}
        assert set(line_rows["source"].unique().to_list()) <= {"newave", "novomodelo"}
        assert "net_flow_mw" in dataset.summary["variable"].to_list()

    def test_line_percentiles_populate_metadata_when_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
            novomodelo_line_pct=pl.DataFrame(
                {
                    "entity_id": [0],
                    "stage_id": [0],
                    "net_flow_mw_p10": [200.0],
                    "net_flow_mw_p50": [240.0],
                    "net_flow_mw_p90": [280.0],
                }
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        line_pct = dataset.render.line
        assert isinstance(line_pct, pl.DataFrame)
        assert not line_pct.is_empty()
        assert {"net_flow_mw_p10", "net_flow_mw_p50", "net_flow_mw_p90"}.issubset(
            set(line_pct.columns)
        )

    def test_line_percentiles_stay_empty_when_novomodelo_output_lacks_them(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No percentile mock: no ``simulation/exchanges`` partition under
        the case's output dir, so the reader degrades to its own empty
        default and no band is fabricated (deterministic-tree caveat)."""
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        line_pct = dataset.render.line
        assert isinstance(line_pct, pl.DataFrame)
        assert line_pct.is_empty()

    def test_line_bounds_is_polars_with_the_expected_columns(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        line_bounds = dataset.render.line_bounds
        assert isinstance(line_bounds, pl.DataFrame)
        assert {"line_id", "stage_id", "direct_mw", "reverse_mw"}.issubset(
            set(line_bounds.columns)
        )
        assert line_bounds.row(0, named=True)["direct_mw"] == 1200.0

    def test_line_meta_has_the_nested_capacity_shape(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        line_meta = dataset.render.line_meta
        assert isinstance(line_meta, list)
        assert line_meta[0]["id"] == 0
        assert line_meta[0]["capacity"]["direct_mw"] == 1000.0
        assert line_meta[0]["capacity"]["reverse_mw"] == 1000.0
        assert line_meta[0]["name"] == "SE-S"

    def test_network_tab_renders_in_the_html_report(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=2, origem_mw=250.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)
        html = build_comparison_report(dataset)

        assert "Line Net Flow" in html
        assert "No line interchange data available." not in html
        assert "Plotly.newPlot" in html

    def test_unresolved_corridors_are_reported(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_se_s_line())
        decomp_dir, novomodelo_output_dir = self._case_dirs(tmp_path)
        # NE (code 3) has no realizing line in this case's lines.json.
        _patch_network(
            monkeypatch,
            id_map=_decomp_id_map_three_subsystems(),
            interc_frame=_dec_oper_interc_frame(de=1, para=3, origem_mw=90.0),
            novomodelo_line_means=pl.DataFrame(
                {"entity_id": [0], "stage_id": [0], "net_flow_mw": [240.0]}
            ),
        )

        with dx.collect() as collected:
            dataset = build_decomp_dataset(decomp_dir, novomodelo_output_dir)

        [finding] = [
            d for d in collected if d.code == "decomp-result-entity-unresolved"
        ]
        assert finding.table is not None
        assert ["line", "1 -> 3"] in finding.table.rows
        line_rows = dataset.tidy.filter(pl.col("entity_type") == "line")
        assert line_rows.is_empty()
