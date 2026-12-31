"""Core kernels + dataset-build tests for ``comparators.decomp.results``.

Covers the pure-function kernels (``_stage_rows``/``_scenario_mean``/
``_map_entities``/``_result_comparisons``/``_bus_side``) plus
``build_decomp_dataset``'s base dataset-assembly, shared-case-build, and
single-parse tests.
"""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    SystemAlignment,
    SystemEntities,
    align_systems,
)
from novomodelo_bridge.comparators.decomp.results import (
    _BUS_VARIABLES,
    _CANONICAL_VARIABLE,
    _HYDRO_VARIABLES,
    _THERMAL_VARIABLES,
    _aligned_result_comparisons,
    _AlignedDecompFrames,
    _bus_side,
    _dec_oper_hydro_stage_frame,
    _energy_balance_frames,
    _hydro_side,
    _map_entities,
    _novomodelo_hydro,
    _novomodelo_hydro_percentiles,
    _result_comparisons,
    _scenario_mean,
    _stage_rows,
    _storage_floors,
    _thermal_side,
    _verbatim_read_fields,
    _weighted_group_mean,
    align_case_entities,
    build_decomp_dataset,
    plants_left_out,
)
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.case_identity import EntityNames
from novomodelo_bridge.core.errors import FieldParseError, SourceFileError
from novomodelo_bridge.core.units import MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.files import DecompFiles
from novomodelo_bridge.decomp.id_map import DecompIdMap
from tests._asymmetric_case import (
    FAMILIES,
    AsymmetricScenario,
    asymmetric_scenario,
    solved_case_spec,
)
from tests.comparators.conftest import (
    _aligned_fixture,
    _no_dec_oper,
    _patch_aligned_frames,
    _patch_deficit_readers,
    _patch_ree_sources,
    _patch_shared_case,
    _ree_id_map,
    _usih_frame,
    _write_generic_constraints_case,
)
from tests.conftest import _FakeDadger as _ConstraintFakeDadger
from tests.conftest import make_decomp_case
from tests.novomodelo_output_builders import build_solved_case


def _source_frame() -> pl.DataFrame:
    """Two stages of one plant: per-block rows plus the stage-aggregate row."""
    return pl.DataFrame(
        {
            "estagio": [1, 1, 1, 2, 2, 2],
            "no": [1, 1, 1, 2, 2, 2],
            "patamar": [1.0, 2.0, None, 1.0, 2.0, None],
            "duracao": [24.0, 144.0, None, 24.0, 144.0, None],
            "codigo_usina": [10, 10, 10, 10, 10, 10],
            "geracao_MW": [120.0, 60.0, 68.57, 100.0, 50.0, 57.14],
        }
    )


class TestStageRows:
    def test_prefers_the_aggregate_row(self) -> None:
        rows = _stage_rows(_source_frame())
        assert len(rows) == 2
        assert "patamar" not in rows.columns
        assert rows["geracao_MW"].to_list() == [68.57, 57.14]

    def test_falls_back_to_block_rows_when_absent(self) -> None:
        frame = _source_frame().filter(pl.col("patamar").is_not_null())
        rows = _stage_rows(frame)
        assert len(rows) == 4


class TestWeightedGroupMean:
    """The shared kernel `_scenario_mean` and
    `_probability_weighted_stage_cost` both delegate to."""

    def test_weighted_mean_matches_the_probability_weighted_expectation(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3],
                "probabilidade": [0.6, 0.4],
                "geracao_MW": [100.0, 20.0],
            }
        )
        out = _weighted_group_mean(frame, ["estagio"], ["geracao_MW"])
        assert out["geracao_MW"].to_list() == [pytest.approx(0.6 * 100.0 + 0.4 * 20.0)]

    def test_zero_weight_sum_falls_back_to_the_plain_mean(self) -> None:
        """The ``1e-12`` guard: a group whose weights sum to ~0 must use the
        plain mean instead of dividing by zero."""
        frame = pl.DataFrame(
            {
                "estagio": [3, 3],
                "probabilidade": [0.0, 0.0],
                "geracao_MW": [10.0, 30.0],
            }
        )
        out = _weighted_group_mean(frame, ["estagio"], ["geracao_MW"])
        assert out["geracao_MW"].to_list() == [pytest.approx(20.0)]

    def test_agrees_with_scenario_means_weighted_branch(self) -> None:
        """`_scenario_mean`'s weighted branch is exactly this kernel applied
        to its own joined frame -- calling it directly on the same shape must
        reproduce the identical per-group value."""
        joined = pl.DataFrame(
            {
                "estagio": [3, 3],
                "codigo_usina": [10, 10],
                "cenario": [1, 2],
                "geracao_MW": [100.0, 20.0],
                "probabilidade": [0.6, 0.4],
            }
        )
        via_kernel = _weighted_group_mean(
            joined, ["estagio", "codigo_usina"], ["geracao_MW"]
        )

        frame = joined.drop("probabilidade")
        probabilities = joined.select("estagio", "cenario", "probabilidade")
        via_scenario_mean = _scenario_mean(
            frame,
            "estagio",
            ["geracao_MW"],
            entity_column="codigo_usina",
            probabilities=probabilities,
        )

        assert via_kernel["geracao_MW"].to_list() == pytest.approx(
            via_scenario_mean["geracao_MW"].to_list()
        )


class TestScenarioMean:
    def test_averages_over_nodes(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3, 3],
                "codigo_usina": [10, 10, 10],
                "geracao_MW": [10.0, 20.0, 60.0],
            }
        )
        out = _scenario_mean(
            frame, "estagio", ["geracao_MW"], entity_column="codigo_usina"
        )
        assert out["geracao_MW"].to_list() == [30.0]

    def test_probability_weighted_fan_stage_differs_from_unweighted(self) -> None:
        """A fan stage (3) with unequal (0.6/0.4) opening probabilities must
        be weighted, not plainly averaged; a single-scenario stage (1) must
        be unaffected -- a weighted mean over one row is that row's value."""
        frame = pl.DataFrame(
            {
                "estagio": [1, 3, 3],
                "cenario": [1, 1, 2],
                "codigo_usina": [10, 10, 10],
                "geracao_MW": [50.0, 100.0, 20.0],
            }
        )
        probabilities = pl.DataFrame(
            {
                "estagio": [1, 3, 3],
                "cenario": [1, 1, 2],
                "probabilidade": [1.0, 0.6, 0.4],
            }
        )

        weighted = _scenario_mean(
            frame,
            "estagio",
            ["geracao_MW"],
            entity_column="codigo_usina",
            probabilities=probabilities,
        )
        unweighted = _scenario_mean(
            frame, "estagio", ["geracao_MW"], entity_column="codigo_usina"
        )

        weighted_by_stage = dict(
            zip(weighted["estagio"].to_list(), weighted["geracao_MW"].to_list())
        )
        unweighted_by_stage = dict(
            zip(unweighted["estagio"].to_list(), unweighted["geracao_MW"].to_list())
        )
        # Fan stage: weighted mean = 0.6*100 + 0.4*20 = 68.0, NOT the
        # unweighted mean(100, 20) = 60.0.
        assert weighted_by_stage[3] == pytest.approx(0.6 * 100.0 + 0.4 * 20.0)
        assert weighted_by_stage[3] != pytest.approx(unweighted_by_stage[3])
        # Deterministic single-scenario stage: unaffected by weighting.
        assert weighted_by_stage[1] == pytest.approx(unweighted_by_stage[1])
        assert weighted_by_stage[1] == pytest.approx(50.0)

    def test_none_probabilities_keeps_the_unweighted_default(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3, 3],
                "cenario": [1, 2, 3],
                "codigo_usina": [10, 10, 10],
                "geracao_MW": [10.0, 20.0, 60.0],
            }
        )
        out = _scenario_mean(
            frame,
            "estagio",
            ["geracao_MW"],
            entity_column="codigo_usina",
            probabilities=None,
        )
        assert out["geracao_MW"].to_list() == [30.0]

    def test_empty_probabilities_frame_keeps_the_unweighted_default(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [3, 3, 3],
                "cenario": [1, 2, 3],
                "codigo_usina": [10, 10, 10],
                "geracao_MW": [10.0, 20.0, 60.0],
            }
        )
        out = _scenario_mean(
            frame,
            "estagio",
            ["geracao_MW"],
            entity_column="codigo_usina",
            probabilities=pl.DataFrame(),
        )
        assert out["geracao_MW"].to_list() == [30.0]

    def test_frame_without_cenario_column_keeps_the_unweighted_default(self) -> None:
        """A frame with no ``cenario`` column of its own (e.g. a table
        `_stage_rows` already collapsed past the scenario axis) must ignore
        *probabilities* entirely rather than fail trying to join on a column
        that does not exist."""
        frame = pl.DataFrame(
            {
                "estagio": [3, 3, 3],
                "codigo_usina": [10, 10, 10],
                "geracao_MW": [10.0, 20.0, 60.0],
            }
        )
        probabilities = pl.DataFrame(
            {"estagio": [3], "cenario": [1], "probabilidade": [0.9]}
        )
        out = _scenario_mean(
            frame,
            "estagio",
            ["geracao_MW"],
            entity_column="codigo_usina",
            probabilities=probabilities,
        )
        assert out["geracao_MW"].to_list() == [30.0]


class TestScenarioMeanCompositeKey:
    """Grouping by a composite entity key -- an interchange
    corridor's ``(de, para)`` code pair, not a single entity code."""

    def test_averages_over_nodes_per_corridor(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [1, 1, 1, 1],
                "codigo_submercado_de": [1, 1, 2, 2],
                "codigo_submercado_para": [2, 2, 3, 3],
                "intercambio_origem_MW": [100.0, 120.0, 10.0, 30.0],
            }
        )
        out = _scenario_mean(
            frame,
            "estagio",
            ["intercambio_origem_MW"],
            entity_column=["codigo_submercado_de", "codigo_submercado_para"],
        )
        by_pair = {
            (row["codigo_submercado_de"], row["codigo_submercado_para"]): row[
                "intercambio_origem_MW"
            ]
            for row in out.iter_rows(named=True)
        }
        assert by_pair == {(1, 2): 110.0, (2, 3): 20.0}


class TestMapEntities:
    def test_maps_codes_and_rebases_stages(self) -> None:
        frame = pl.DataFrame({"estagio": [1, 2], "codigo_usina": [10, 10]})
        mapped, unmapped = _map_entities(frame, "codigo_usina", {10: 4})
        assert mapped["entity_id"].to_list() == [4, 4]
        assert mapped["stage_id"].to_list() == [0, 1]
        assert unmapped == []

    def test_reports_unmapped_codes_instead_of_dropping_silently(self) -> None:
        frame = pl.DataFrame({"estagio": [1, 1], "codigo_usina": [10, 99]})
        mapped, unmapped = _map_entities(frame, "codigo_usina", {10: 4})
        assert mapped["entity_id"].to_list() == [4]
        assert unmapped == [99]

    def test_keeps_the_original_code_as_newave_code(self) -> None:
        """``build_decomp_dataset`` needs the reference code back to fill
        ``ResultComparison.newave_code`` -- ``_map_entities`` must not drop it
        once it has been used to derive ``entity_id``."""
        frame = pl.DataFrame({"estagio": [1, 2], "codigo_usina": [10, 10]})
        mapped, _unmapped = _map_entities(frame, "codigo_usina", {10: 4})
        assert mapped["newave_code"].to_list() == [10, 10]


class TestResultComparisons:
    """``_result_comparisons`` joins one level's two frames into the
    ``ResultComparison`` rows that feed ``build_decomp_dataset``."""

    def _pair(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        source = pl.DataFrame(
            {
                "entity_id": [0, 1],
                "newave_code": [10, 11],
                "stage_id": [0, 0],
                "geracao_MW": [100.0, 50.0],
            }
        )
        novomodelo = pl.DataFrame(
            {
                "entity_id": [0, 1],
                "stage_id": [0, 0],
                "generation_mw": [90.0, 50.0],
            }
        )
        return source, novomodelo

    def test_emits_one_result_comparison_per_row_with_the_canonical_variable(
        self,
    ) -> None:
        source, novomodelo = self._pair()
        results = _result_comparisons(
            source, novomodelo, _HYDRO_VARIABLES, names={0: "A", 1: "B"}
        )
        assert {r.variable for r in results} == {"generation_mw"}
        by_id = {r.novomodelo_id: r for r in results}
        assert by_id[0].newave_code == 10
        assert by_id[0].entity_name == "A"
        assert by_id[0].entity_type == "hydro"
        assert by_id[0].stage == 0
        assert by_id[0].newave_value == 100.0
        assert by_id[0].novomodelo_value == 90.0
        assert by_id[0].abs_diff == pytest.approx(10.0)
        assert by_id[0].rel_diff == pytest.approx(0.1)
        assert by_id[1].newave_code == 11
        assert by_id[1].abs_diff == pytest.approx(0.0)

    def test_variables_missing_on_either_side_are_skipped(self) -> None:
        source, novomodelo = self._pair()
        results = _result_comparisons(source, novomodelo, _HYDRO_VARIABLES, names={})
        # Only generation's columns are present in both frames.
        assert {r.variable for r in results} == {"generation_mw"}

    def test_empty_join_yields_no_results(self) -> None:
        source = pl.DataFrame(
            {
                "entity_id": [0],
                "newave_code": [10],
                "stage_id": [0],
                "geracao_MW": [1.0],
            }
        )
        novomodelo = pl.DataFrame(
            {"entity_id": [9], "stage_id": [9], "generation_mw": [1.0]}
        )
        assert _result_comparisons(source, novomodelo, _HYDRO_VARIABLES, names={}) == []

    def test_a_bus_without_load_gets_no_net_import_row(self) -> None:
        # Novomodelo has no net import on the fictitious subsystem FC, which
        # carries no load; DECOMP reports one there all the same.
        source = pl.DataFrame(
            {
                "entity_id": [0, 3],
                "newave_code": [1, 11],
                "stage_id": [0, 0],
                "intercambio_liquido_MW": [-1500.0, 0.0],
            }
        )
        novomodelo = pl.DataFrame(
            {"entity_id": [0, 3], "stage_id": [0, 0], "net_import_mw": [-1400.0, None]}
        )

        results = _result_comparisons(
            source, novomodelo, _BUS_VARIABLES, names={0: "SE", 3: "FC"}
        )

        assert [(r.entity_name, r.variable, r.newave_value) for r in results] == [
            ("SE", "net_import_mw", -1500.0)
        ]

    def test_canonical_variable_covers_every_variable_spec(self) -> None:
        """Every ``_Variable`` spec this module ships must resolve to a
        canonical chart name -- a spec with no entry would raise a
        ``KeyError`` deep inside ``_result_comparisons``."""
        all_vars = _HYDRO_VARIABLES + _THERMAL_VARIABLES + _BUS_VARIABLES
        assert len(all_vars) == 9
        canonical_names = {_CANONICAL_VARIABLE[(v.level, v.name)] for v in all_vars}
        assert canonical_names == {
            "generation_mw",
            "turbined_m3s",
            "spillage_m3s",
            "outflow_m3s",
            "storage_final_hm3",
            "deficit_mw",
            "spot_price",
            "net_import_mw",
        }


class TestBuildDecompDataset:
    """``build_decomp_dataset`` assembles the canonical dataset for the
    DECOMP variables via the shared ``_read_aligned_frames`` seam."""

    def test_dataset_validates_with_the_canonical_variables(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_fixture())

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        dataset.validate()
        assert set(dataset.summary["variable"].to_list()) == {
            "generation_mw",
            "turbined_m3s",
            "spillage_m3s",
            "outflow_m3s",
            "storage_final_hm3",
            "deficit_mw",
            "spot_price",
            # derived realized hydro productivity (both fixture
            # plants turbine well above the zero-guard on both sides).
            "productivity_mw_per_m3s",
        }

    def test_tidy_sources_are_newave_and_novomodelo_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_fixture())

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert set(dataset.tidy["source"].unique().to_list()) == {
            "newave",
            "novomodelo",
        }

    def test_hydro_storage_rows_compare_useful_volume(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The novomodelo-side value must be ``useful_storage_hm3`` (already
        ``storage_final_hm3`` minus the ``_storage_floors`` floor, upstream in
        ``_novomodelo_hydro``),
        not the raw absolute ``storage_final_hm3``."""
        _patch_aligned_frames(monkeypatch, _aligned_fixture())

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        novomodelo_storage = (
            dataset.tidy.filter(
                (pl.col("variable") == "storage_final_hm3")
                & (pl.col("source") == "novomodelo")
            )
            .sort("entity_id")["value"]
            .to_list()
        )
        assert novomodelo_storage == [480.0, 300.0]

    def test_result_codes_the_deck_does_not_declare_are_reported_and_left_out(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        aligned = dataclasses.replace(
            _aligned_fixture(),
            unmapped={"hydro": [70, 99], "thermal": [86, 224], "bus": []},
        )
        _patch_aligned_frames(monkeypatch, aligned)
        _patch_empty_registry(monkeypatch)
        _patch_shared_case(
            monkeypatch,
            id_map=DecompIdMap(
                bus_codes=(), bus_names=(), coupling_only_codes=(70, 90)
            ),
        )

        with dx.collect() as collected:
            dataset = build_decomp_dataset(tmp_path, tmp_path)

        # An idle plant (70) is the deck's: it is left out, not unresolved.
        [finding] = [
            d for d in collected if d.code == "decomp-result-entity-unresolved"
        ]
        assert finding.severity is dx.Severity.WARNING
        assert finding.table is not None
        assert finding.table.rows == [["hydro", 99], ["thermal", 86], ["thermal", 224]]
        thermal_codes = {
            r.newave_code for r in dataset.render.results if r.entity_type == "thermal"
        }
        assert not thermal_codes & {86, 224}
        assert dataset.metadata["unmapped"] == [70, 90]

    def test_calls_the_shared_stat_kernel_not_a_local_reimplementation(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``top_divergences``/``footer_counts`` are only populated by
        ``analyze.build_results_dataset``, so their presence is proof that
        function ran instead of a locally re-derived summary."""
        _patch_aligned_frames(monkeypatch, _aligned_fixture())

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert "top_divergences" in dataset.metadata
        assert "footer_counts" in dataset.metadata

    def test_empty_comparison_returns_a_schema_valid_empty_dataset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fixture = _aligned_fixture()
        nothing = SystemEntities((), (), (), ())
        empty = _AlignedDecompFrames(
            alignment=align_systems(nothing, nothing),
            source_hydro=fixture.source_hydro.clear(),
            source_thermal=fixture.source_thermal.clear(),
            source_bus=fixture.source_bus.clear(),
            novomodelo_hydro=fixture.novomodelo_hydro.clear(),
            novomodelo_thermal=fixture.novomodelo_thermal.clear(),
            novomodelo_bus=fixture.novomodelo_bus.clear(),
            hydro_names={},
            thermal_names={},
            bus_names={},
            unmapped={"hydro": [], "thermal": [], "bus": []},
        )
        _patch_aligned_frames(monkeypatch, empty)

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        dataset.validate()
        assert dataset.tidy.is_empty()
        assert dataset.summary.is_empty()
        assert dataset.metadata["unmapped"] == []


class TestBusSideExcludesTranshipment:
    """The converter-created transhipment bus (``DecompIdMap.transhipment_bus_id``)
    has no source-model subsystem code -- it is referenced only by name in
    ``IA`` records, never emitted as an ``SB`` row -- so it can never appear
    among the ``codigo_submercado`` values ``_bus_side`` reads from the
    source model's system results table. The code -> id mapping ``_bus_side``
    builds its rows from (``{code: id_map.bus_id(code) for code in
    id_map.bus_codes}``) only ever holds values in ``range(len(bus_codes))``,
    one short of ``transhipment_bus_id`` -- a structural guarantee, not a
    filter, which this test pins."""

    def test_bus_side_never_emits_the_transhipment_bus_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        id_map = DecompIdMap(bus_codes=(1, 2), bus_names=("SUDESTE", "SUL"))
        source_frame = pl.DataFrame(
            {
                "estagio": [1, 1],
                "no": [1, 1],
                "patamar": [None, None],
                "codigo_submercado": [1, 2],
                "deficit_MW": [0.0, 0.0],
                "cmo": [40.0, 45.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_args, **_kwargs: source_frame,
        )
        bus_codes = {code: id_map.bus_id(code) for code in id_map.bus_codes}

        mapped, unmapped = _bus_side(tmp_path, bus_codes)

        assert unmapped == []
        assert id_map.transhipment_bus_id not in mapped["entity_id"].to_list()


def _patch_empty_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``hidr.dat`` registry with no plant, for a deck without ``UH``."""
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.case.DecompCase.hidr",
        property(lambda _self: pd.DataFrame(columns=["nome_usina", "submercado"])),
    )


def _decomp_files_stub(tmp_path: Path) -> DecompFiles:
    return DecompFiles(
        revision="rv0",
        dadger=tmp_path / "dadger.rv0",
        vazoes=tmp_path / "vazoes.rv0",
        hidr=tmp_path / "hidr.dat",
        dadgnl=None,
        renovaveis=None,
        polinjus=None,
        libs_restricao_eletrica=None,
        cortesh=None,
        cortes=None,
    )


def _patch_discoverable_deck_with_no_sb(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Make deck discovery and ``Dadger.read`` succeed but hand back a deck
    with no ``SB`` register, so ``DecompIdMap.from_dadger`` reaches its real
    ``FieldParseError`` parse-boundary raise (rather than the discovery
    failure the bare-``tmp_path`` tests exercise)."""
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.case.discover_decomp_files",
        lambda _src: _decomp_files_stub(tmp_path),
    )
    monkeypatch.setattr(
        "idecomp.decomp.Dadger.read", lambda _path: _ConstraintFakeDadger()
    )


class TestBuildDecompDatasetSharedCaseBuild:
    """A deck that cannot be read raises a typed error at the one
    ``DecompCase`` built at the top of ``build_decomp_dataset``; no
    section of the dataset degrades to an empty result on its own."""

    def test_deckless_directory_raises_the_typed_discovery_error(
        self, tmp_path: Path
    ) -> None:
        """A bare directory (no ``caso.dat``) raises ``SourceFileError`` at
        the shared case build, not a per-section ``None`` degrade."""
        with pytest.raises(SourceFileError):
            build_decomp_dataset(tmp_path, tmp_path)

    def test_discoverable_deck_with_no_sb_records_raises_field_parse_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A discoverable, readable deck whose ``SB`` register is absent
        raises the typed parse-boundary ``FieldParseError`` from
        ``DecompIdMap.from_dadger`` (via the shared case's ``id_map``) at the
        same first-touch position ``_read_aligned_frames`` reaches it."""
        _patch_discoverable_deck_with_no_sb(monkeypatch, tmp_path)

        with pytest.raises(FieldParseError):
            build_decomp_dataset(tmp_path, tmp_path)


def _minimal_sist_frame() -> pl.DataFrame:
    """One stage, one bus -- the minimal ``dec_oper_sist``-shaped row both
    ``_bus_side`` and ``_energy_balance_frames`` read (the single-parse spy
    exercises the real, unmocked ``_read_aligned_frames``,
    so its own readers need a real-enough frame instead of the
    ``_read_aligned_frames``-level stub every other fixture in this module
    uses)."""
    return pl.DataFrame(
        {
            "estagio": [1],
            "no": [1],
            "cenario": [1],
            "patamar": [None],
            "codigo_submercado": [1],
            "deficit_MW": [0.0],
            "cmo": [40.0],
        }
    )


class TestBuildDecompDatasetSingleParse:
    """`build_decomp_dataset` parses the deck exactly
    once via the shared `DecompCase`, no matter how many of the three
    historical parse sites (read/align, the Network/Productivity/REE/
    evaporation id map, and the Constraints-tab census) a given run
    exercises. Unlike every other fixture in this module, these tests do
    NOT patch ``_read_aligned_frames`` away -- that seam is itself one of
    the three sites under test, so it must run for real."""

    def test_dadger_read_invoked_exactly_once_for_the_whole_build(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A spy on the public ``idecomp.decomp.Dadger.read`` entry point --
        the seam every one of the three historical parse sites called
        through -- sees exactly one invocation for a whole
        ``build_decomp_dataset`` run that exercises all three, down from
        three separate ``discover_decomp_files -> Dadger.read ->
        DecompIdMap.from_dadger`` parses."""
        decomp_dir = tmp_path / "deck"
        case_dir = tmp_path / "case"
        constraints = [
            {
                "id": 0,
                "name": "VminOP_1",
                "description": "unrecognized family/id -- exercises the "
                "census build without needing a matching register record",
                "expression": "",
                "slack": {"enabled": True, "penalty": 1000.0},
            }
        ]
        output_dir = _write_generic_constraints_case(case_dir, constraints, [])

        dadger = _ConstraintFakeDadger(
            sb=pd.DataFrame({"codigo_submercado": [1], "nome_submercado": ["SE"]}),
            dp=pd.DataFrame(
                {
                    "estagio": [1, 2],
                    "codigo_submercado": [1, 1],
                    "numero_patamares": [1, 1],
                    "duracao_1": [168.0, 528.0],
                }
            ),
        )
        setattr(dadger, "dt", SimpleNamespace(ano=2026, mes=1, dia=3))
        spy = MagicMock(return_value=dadger)
        monkeypatch.setattr("idecomp.decomp.Dadger.read", spy)
        _patch_deficit_readers(monkeypatch)
        _patch_empty_registry(monkeypatch)
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.case.discover_decomp_files",
            lambda _src: _decomp_files_stub(decomp_dir),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame([{"codigo_usina": 999, "estagio": 1}]),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            lambda *_a, **_k: _usih_frame([{"codigo_usina": 998, "estagio": 1}]),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist",
            lambda *_a, **_k: _minimal_sist_frame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_bus_aggregates",
            lambda *_a, **_k: pl.DataFrame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_hydro_bus_labels",
            lambda *_a, **_k: {},
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.constraints.evaluate_lhs_novomodelo",
            lambda *_a, **_k: pl.DataFrame(),
        )

        dataset = build_decomp_dataset(decomp_dir, output_dir)

        assert spy.call_count == 1
        # Sanity: the Constraints-tab census build (the third historical
        # parse site) actually ran as part of this build.
        assert dataset.render.gc_constraints == constraints

    def test_dataset_equal_across_base_ree_and_constraints_sections(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ComparisonDataset-equality regression: one ``build_decomp_dataset``
        run exercising the hydro/thermal/bus base variables, the REE rollup,
        and the Constraints-tab DECOMP-side LHS together -- all three reuse
        the SAME shared case's ``id_map``/``dadger`` -- reproduces exactly
        the values each section's own dedicated test (``TestBuildDecompDataset``,
        ``TestBuildDecompDatasetRee``, ``TestBuildDecompDatasetConstraints``)
        independently verifies in isolation. A behaviour-preserving
        consolidation of the three parse sites cannot change any of these."""
        _patch_aligned_frames(monkeypatch, _aligned_fixture())
        _patch_shared_case(monkeypatch, id_map=_ree_id_map())
        _patch_ree_sources(monkeypatch)
        case_dir = tmp_path / "case"
        constraints = [
            {
                "id": 0,
                "name": "RHE_115",
                "description": "RHE stored-energy constraint 115",
                "expression": "@rho_acum_mwh_h0 * hydro_storage_final(0)",
                "slack": {"enabled": True, "penalty": 1000.0},
            }
        ]
        bound_rows = [
            {
                "constraint_id": 0,
                "stage_id": 0,
                "block_id": None,
                "bound_lower": 3097.40,
                "bound_upper": None,
            }
        ]
        output_dir = _write_generic_constraints_case(case_dir, constraints, bound_rows)
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(
                {
                    "estagio": [1],
                    "no": [1],
                    "cenario": [1],
                    "codigo_restricao": [115],
                    "valor_MW": [2951.58],
                    "violacao_absoluta_MW": [145.83],
                }
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.constraints.evaluate_lhs_novomodelo",
            lambda *_a, **_k: pl.DataFrame(
                {"constraint_id": [0], "stage_id": [0], "lhs_value": [3000.0]}
            ),
        )

        dataset = build_decomp_dataset(case_dir, output_dir)
        dataset.validate()

        # Base hydro/thermal/bus/productivity variables (TestBuildDecompDataset).
        assert set(dataset.summary["variable"].to_list()) >= {
            "generation_mw",
            "turbined_m3s",
            "spillage_m3s",
            "outflow_m3s",
            "storage_final_hm3",
            "deficit_mw",
            "spot_price",
            "productivity_mw_per_m3s",
        }
        # No coupling-only UH row, so no deck plant is left out.
        assert dataset.metadata["unmapped"] == []

        # REE rollup (TestBuildDecompDatasetRee).
        ree_rows = dataset.tidy.filter(pl.col("entity_type") == "ree")
        assert set(ree_rows["variable"].unique().to_list()) == {
            "ena_mwmes",
            "earm_final_mwmes",
        }
        assert set(ree_rows["source"].unique().to_list()) == {"newave", "novomodelo"}

        # Constraints tab DECOMP-side LHS, derived via the shared case's
        # dadger/id_map (TestBuildDecompDatasetConstraints).
        assert dataset.render.gc_constraints == constraints
        nw_row = dataset.render.gc_lhs_newave.row(0, named=True)
        assert nw_row["constraint_id"] == 0
        assert nw_row["stage_id"] == 0
        # valor_MW (stage-average MW) over the stage's hours, in MWh.
        assert nw_row["lhs_value"] == pytest.approx(2951.58 * MEAN_MONTH_HOURS)
        cb_row = dataset.render.gc_lhs_novomodelo.row(0, named=True)
        assert cb_row == {"constraint_id": 0, "stage_id": 0, "lhs_value": 3000.0}


class TestHydroDefinitions:
    """The DECOMP-side hydro values follow novomodelo's definitions."""

    def test_outflow_leaves_out_the_diversion(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # dec_oper_usih's defluent flow 18 = turbined 10 + spilled 5 + diverted 3.
        usih = pl.DataFrame(
            {
                "codigo_usina": [314],
                "estagio": [1],
                "cenario": [1],
                "patamar": [None],
                "geracao_MW": [100.0],
                "vazao_turbinada_m3s": [10.0],
                "vazao_vertida_m3s": [5.0],
                "vazao_desviada_m3s": [3.0],
                "vazao_defluente_m3s": [18.0],
                "volume_util_final_hm3": [1.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_args, **_kwargs: usih,
        )

        frame, unmapped = _hydro_side(tmp_path, {314: 0})

        outflow = next(v for v in _HYDRO_VARIABLES if v.name == "outflow")
        assert unmapped == []
        assert frame[outflow.source_column].to_list() == [15.0]

    def test_storage_bands_are_on_useful_volume(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        bands = pl.DataFrame(
            {
                "entity_id": [0],
                "stage_id": [0],
                "storage_final_hm3_p10": [150.0],
                "storage_final_hm3_p50": [200.0],
                "storage_final_hm3_p90": [250.0],
                "turbined_m3s_p50": [7.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_percentiles",
            lambda _dir: bands,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_metadata",
            lambda _dir: {0: {"min_storage_hm3": 100.0}},
        )

        assert _novomodelo_hydro_percentiles(tmp_path).row(0, named=True) == {
            "entity_id": 0,
            "stage_id": 0,
            "storage_final_hm3_p10": 50.0,
            "storage_final_hm3_p50": 100.0,
            "storage_final_hm3_p90": 150.0,
            "turbined_m3s_p50": 7.0,
        }


class TestLockedStorageFloor:
    """A plant that ``constraints/hydro_bounds.parquet`` locks at one value on
    each stage of the study, a value that may change between stages, measures
    useful volume from the value locked on each stage, as
    ``read_novomodelo_stage_storage_floors`` gives it; a stage it gives no
    floor measures from the plant's ``min_storage_hm3``."""

    def test_locked_floor_replaces_the_entity_minimum_on_its_stage_only(
        self,
    ) -> None:
        frame = pl.DataFrame({"entity_id": [0, 0, 1, 2], "stage_id": [0, 1, 0, 0]})

        floors = _storage_floors(
            frame,
            {0: {"min_storage_hm3": 100.0}, 1: {"min_storage_hm3": 20.0}},
            {0: {0: 300.0}},
        )

        assert floors.sort("entity_id", "stage_id").rows() == [
            (0, 0, 300.0),
            (0, 1, 100.0),
            (1, 0, 20.0),
            (2, 0, 0.0),
        ]

    def test_storage_bands_start_at_the_locked_volume_of_each_stage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        bands = pl.DataFrame(
            {
                "entity_id": [0, 0],
                "stage_id": [0, 1],
                "storage_final_hm3_p10": [150.0, 150.0],
                "storage_final_hm3_p50": [200.0, 200.0],
                "storage_final_hm3_p90": [250.0, 250.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_percentiles",
            lambda _dir: bands,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_metadata",
            lambda _dir: {0: {"min_storage_hm3": 100.0}},
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_stage_storage_floors",
            lambda _dir: {0: {0: 200.0}},
        )

        assert _novomodelo_hydro_percentiles(tmp_path).sort("stage_id").rows() == [
            (0, 0, -50.0, 0.0, 50.0),
            (0, 1, 50.0, 100.0, 150.0),
        ]

    def test_useful_storage_is_zero_only_on_the_locked_stage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        means = pl.DataFrame(
            {
                "entity_id": [0, 0],
                "stage_id": [0, 1],
                "storage_final_hm3": [200.0, 200.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_means",
            lambda _dir: means,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_metadata",
            lambda _dir: {0: {"min_storage_hm3": 100.0}},
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_stage_storage_floors",
            lambda _dir: {0: {0: 200.0}},
        )

        hydro, _names = _novomodelo_hydro(tmp_path)

        assert hydro.sort("stage_id")["useful_storage_hm3"].to_list() == [0.0, 100.0]

    def test_useful_storage_is_zero_at_the_locked_volume(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        means = pl.DataFrame(
            {
                "entity_id": [0, 1],
                "stage_id": [0, 0],
                "storage_final_hm3": [200.0, 200.0],
            }
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_means",
            lambda _dir: means,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_hydro_metadata",
            lambda _dir: {
                0: {"min_storage_hm3": 100.0},
                1: {"min_storage_hm3": 100.0},
            },
        )
        monkeypatch.setattr(
            "novomodelo_bridge.novomodelo.readers.read_novomodelo_stage_storage_floors",
            lambda _dir: {0: {0: 200.0}},
        )

        hydro, _names = _novomodelo_hydro(tmp_path)

        assert hydro.sort("entity_id")["useful_storage_hm3"].to_list() == [0.0, 100.0]


_OPERATION_SIDES = [
    ("read_dec_oper_usih", "dec_oper_usih.csv", _hydro_side),
    ("read_dec_oper_usit", "dec_oper_usit.csv", _thermal_side),
    ("read_dec_oper_sist", "dec_oper_sist.csv", _bus_side),
]
_READ_FAILURES = [
    (FileNotFoundError("not found"), "report-file-missing", "not found"),
    (ValueError("parsed empty"), "report-file-unreadable", "could not be read"),
]


class TestUnavailableOperationTables:
    """A missing or unreadable ``dec_oper_*.csv`` leaves what it feeds empty,
    after one note per table."""

    @pytest.mark.parametrize(("error", "code", "verb"), _READ_FAILURES)
    @pytest.mark.parametrize(("reader", "file_name", "side"), _OPERATION_SIDES)
    def test_result_side_is_empty_after_the_note(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        reader: str,
        file_name: str,
        side: Callable[[Path, dict[int, int]], tuple[pl.DataFrame, list[int]]],
        error: Exception,
        code: str,
        verb: str,
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise error

        monkeypatch.setattr(
            f"novomodelo_bridge.comparators.decomp.results.{reader}", _boom
        )

        with dx.collect() as collected:
            frame, unmapped = side(tmp_path, {1: 0})

        assert frame.is_empty()
        assert unmapped == []
        assert [(d.code, d.title) for d in collected] == [(code, f"{file_name} {verb}")]

    @pytest.mark.parametrize(("error", "code", "verb"), _READ_FAILURES)
    def test_energy_balance_is_empty_after_the_sist_note(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: Exception,
        code: str,
        verb: str,
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise error

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_sist", _boom
        )

        with dx.collect() as collected:
            frames = _energy_balance_frames(tmp_path, {1: 0}, stage_hours={1: 168.0})

        assert all(frame.is_empty() for frame in frames)
        assert [(d.code, d.title) for d in collected] == [
            (code, f"dec_oper_sist.csv {verb}")
        ]

    def test_every_reader_of_one_table_shares_its_note(self, tmp_path: Path) -> None:
        with dx.collect() as collected:
            _hydro_side(tmp_path, {})
            _dec_oper_hydro_stage_frame(tmp_path)
            _bus_side(tmp_path, {})
            _energy_balance_frames(tmp_path, {}, stage_hours={})

        assert len(collected) == 4
        assert [(d.code, d.title) for d in dx.finalize_diagnostics(collected)] == [
            ("report-file-missing", "dec_oper_usih.csv not found"),
            ("report-file-missing", "dec_oper_sist.csv not found"),
        ]


_PRESENT_OPERATION_TABLES: dict[str, Callable[[], pl.DataFrame]] = {
    "read_dec_oper_usih": lambda: _usih_frame([{"codigo_usina": 999, "estagio": 1}]),
    "read_dec_oper_usit": lambda: _usih_frame([{"codigo_usina": 998, "estagio": 1}]),
    "read_dec_oper_sist": _minimal_sist_frame,
}


class TestBuildDecompDatasetWithoutSourceOutput:
    """A deck directory missing DECOMP's output files still builds, with one
    note per missing file. Runs the real ``_read_aligned_frames`` and
    ``_cost_frames``, like `TestBuildDecompDatasetSingleParse`."""

    @staticmethod
    def _bare_deck(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> tuple[Path, Path]:
        decomp_dir = tmp_path / "deck"
        decomp_dir.mkdir()
        constraints = [
            {
                "id": 0,
                "name": "VminOP_1",
                "description": "reads the constraint-side operation tables",
                "expression": "",
                "slack": {"enabled": True, "penalty": 1000.0},
            }
        ]
        output_dir = _write_generic_constraints_case(tmp_path / "case", constraints, [])
        dadger = _ConstraintFakeDadger(
            sb=pd.DataFrame({"codigo_submercado": [1], "nome_submercado": ["SE"]}),
            dp=pd.DataFrame(
                {
                    "estagio": [1, 2],
                    "codigo_submercado": [1, 1],
                    "numero_patamares": [1, 1],
                    "duracao_1": [168.0, 528.0],
                }
            ),
        )
        setattr(dadger, "dt", SimpleNamespace(ano=2026, mes=1, dia=3))
        monkeypatch.setattr("idecomp.decomp.Dadger.read", lambda *_a, **_k: dadger)
        _patch_deficit_readers(monkeypatch)
        _patch_empty_registry(monkeypatch)
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.case.discover_decomp_files",
            lambda _src: _decomp_files_stub(decomp_dir),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_bus_aggregates",
            lambda *_a, **_k: pl.DataFrame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.novomodelo_readers."
            "read_novomodelo_hydro_bus_labels",
            lambda *_a, **_k: {},
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.constraints.evaluate_lhs_novomodelo",
            lambda *_a, **_k: pl.DataFrame(),
        )
        return decomp_dir, output_dir

    def test_every_missing_file_is_one_note_and_the_build_completes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        decomp_dir, output_dir = self._bare_deck(monkeypatch, tmp_path)

        with dx.collect() as collected:
            dataset = build_decomp_dataset(decomp_dir, output_dir)

        notes = dx.finalize_diagnostics(collected)
        titles = [d.title for d in notes]
        for file_name in (
            "relato.rvN",
            "dec_oper_usih.csv",
            "dec_oper_usit.csv",
            "dec_oper_sist.csv",
        ):
            assert titles.count(f"{file_name} not found") == 1
        [relato] = [d for d in notes if d.title == "relato.rvN not found"]
        assert relato.severity is dx.Severity.INFO
        assert "cost breakdown" in relato.summary
        assert dataset.render.nw_costs == {}
        assert dataset.render.results == []

    @pytest.mark.parametrize("missing", sorted(_PRESENT_OPERATION_TABLES))
    def test_one_missing_operation_table_is_its_note_alone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
    ) -> None:
        """The operating-point comparison, which needs the deck's plant
        registry, is stubbed out; its own module tests its notes."""
        decomp_dir, output_dir = self._bare_deck(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.compare_operating_points",
            lambda *_a, **_k: None,
        )
        for reader, frame in _PRESENT_OPERATION_TABLES.items():
            if reader != missing:
                table = frame()
                monkeypatch.setattr(
                    f"novomodelo_bridge.comparators.decomp.results.{reader}",
                    lambda *_a, table=table, **_k: table,
                )

        with dx.collect() as collected:
            build_decomp_dataset(decomp_dir, output_dir)

        def note(reader: str) -> str:
            return f"{reader.removeprefix('read_')}.csv not found"

        core_notes = {note(reader) for reader in _PRESENT_OPERATION_TABLES}
        assert [
            d.title for d in dx.finalize_diagnostics(collected) if d.title in core_notes
        ] == [note(missing)]


# Hydros 1-3 are operated, 50 is a NW plant and 60/61 are coupling-only rows.
_DECK_HYDRO_NAMES = {1: "H A", 2: "H B", 3: "H C", 50: "H NW", 60: "H X", 61: "H Y"}
_DECK_THERMAL_NAMES = {10: "T A", 11: "T B", 12: "T C"}
_DECK_BUS_NAMES = {1: "SE", 2: "S", 3: "NE", 6: "IV"}


def _alignment_deck(tmp_path: Path) -> DecompCase:
    dadger = _ConstraintFakeDadger(
        sb=pd.DataFrame(
            {"codigo_submercado": [1, 2, 3], "nome_submercado": ["SE", "S", "NE"]}
        ),
        uh=pd.DataFrame(
            {
                "codigo_usina": [1, 2, 3, 50, 60, 61],
                "volume_inicial": [50.0, 60.0, 70.0, None, None, None],
                "configuracao_newave": [None, None, None, "NW", None, None],
            }
        ),
        ct=pd.DataFrame(
            {
                "codigo_usina": [10, 11, 12],
                "codigo_submercado": [1, 2, 3],
                "estagio": [1, 1, 1],
                "nome_usina": list(_DECK_THERMAL_NAMES.values()),
            }
        ),
    )
    hidr = pd.DataFrame(
        {
            "nome_usina": [f"{name} " for name in _DECK_HYDRO_NAMES.values()],
            "submercado": [1, 2, 3, 1, 1, 2],
        },
        index=list(_DECK_HYDRO_NAMES),
    )
    return make_decomp_case(tmp_path / "deck", dadger=dadger, hidr=hidr, calendar=[])


def _converted(
    case_dir: Path,
) -> tuple[AsymmetricScenario, Path]:
    """A solved case that skews the operated side of :func:`_alignment_deck` and
    also carries its NW plant."""
    scenario = asymmetric_scenario(
        EntityNames(
            hydros={code: _DECK_HYDRO_NAMES[code] for code in (1, 2, 3)},
            thermals=_DECK_THERMAL_NAMES,
            buses=_DECK_BUS_NAMES,
        )
    )
    compared = EntityNames(
        hydros={**scenario.compared.hydros, 50: "H NW"},
        thermals=scenario.compared.thermals,
        buses=scenario.compared.buses,
    )
    return scenario, build_solved_case(case_dir, solved_case_spec(compared, ()))


def _families(aligned: SystemAlignment) -> dict[str, Alignment]:
    return dict(
        zip(FAMILIES, (aligned.hydros, aligned.thermals, aligned.buses), strict=True)
    )


class TestAlignCaseEntities:
    def test_each_family_pairs_by_code_without_the_plants_decomp_does_not_operate(
        self, tmp_path: Path
    ) -> None:
        scenario, output = _converted(tmp_path / "case")

        aligned = align_case_entities(_alignment_deck(tmp_path), output)

        for family, alignment in _families(aligned).items():
            assert {e.code for e in alignment.only_in_reference} == (
                scenario.only_in_reference[family]
            ), family
            assert {e.code for e in alignment.only_in_compared} == (
                scenario.only_in_compared[family]
            ), family
            assert {r.code for r in alignment.renamed} == scenario.renamed[family]

    def test_each_side_gives_a_pair_its_own_bus(self, tmp_path: Path) -> None:
        scenario, output = _converted(tmp_path / "case")

        aligned = align_case_entities(_alignment_deck(tmp_path), output)

        first_bus, last_bus = (f(scenario.compared.buses) for f in (min, max))
        hydro = next(p for p in aligned.hydros.pairs if p.code == 3)
        thermal = next(p for p in aligned.thermals.pairs if p.code == 12)
        assert (hydro.reference.bus, hydro.compared.bus) == (3, first_bus)
        assert (thermal.reference.bus, thermal.compared.bus) == (3, last_bus)

    def test_gnl_plants_are_thermals_of_the_deck(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, output = _converted(tmp_path / "case")
        case = _alignment_deck(tmp_path)
        case.__dict__["dadgnl"] = object()
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_gnl_model",
            lambda _dadgnl: SimpleNamespace(
                thermals=(SimpleNamespace(code=15, name="GNL", submarket_code=2),)
            ),
        )

        aligned = align_case_entities(case, output)

        assert {
            (e.code, e.name, e.bus) for e in aligned.thermals.only_in_reference
        } >= {(15, "GNL", 2)}

    def test_output_without_system_keeps_the_nw_plant_out(self, tmp_path: Path) -> None:
        scenario, output = _converted(tmp_path / "case")
        shutil.rmtree(tmp_path / "case" / "system")

        aligned = align_case_entities(_alignment_deck(tmp_path), output)

        compared = {p.code for p in aligned.hydros.pairs}
        compared |= {e.code for e in aligned.hydros.only_in_compared}
        assert compared == set(scenario.compared.hydros)


class TestPlantsLeftOut:
    def test_lists_the_coupling_only_rows_and_not_the_nw_plant(
        self, tmp_path: Path
    ) -> None:
        plants = plants_left_out(_alignment_deck(tmp_path))

        assert [(p.entity_type, p.code, p.name) for p in plants] == [
            ("hydro", 60, "H X"),
            ("hydro", 61, "H Y"),
        ]


class TestSideOnlyValues:
    """Plants only one side has, and values only one side gives a pair, are
    kept apart from the comparison."""

    @staticmethod
    def _aligned() -> _AlignedDecompFrames:
        fixture = _aligned_fixture()
        both = [CodedEntity(10, "A", 1)]
        alignment = align_systems(
            SystemEntities([*both, CodedEntity(20, "B", 1)], [], [], []),
            SystemEntities([*both, CodedEntity(30, "C", 2)], [], [], []),
        )
        source = fixture.source_hydro
        novomodelo = fixture.novomodelo_hydro.with_columns(
            pl.col("entity_id").replace(20, 30),
            pl.when(pl.col("entity_id") == 10)
            .then(None)
            .otherwise(pl.col("spillage_m3s"))
            .alias("spillage_m3s"),
        )
        return dataclasses.replace(
            fixture,
            alignment=alignment,
            source_hydro=source,
            novomodelo_hydro=novomodelo,
            source_thermal=pl.DataFrame(),
            source_bus=pl.DataFrame(),
        )

    def test_a_lone_plant_keeps_its_own_values_and_productivity(self) -> None:
        results, one_sided, _ = _aligned_result_comparisons(self._aligned())

        assert {r.newave_code for r in results} == {10}
        values = {(v.entity_id, v.side, v.variable): v.value for v in one_sided}
        assert values[(20, REFERENCE, "generation_mw")] == 60.0
        assert values[(20, REFERENCE, "storage_final_hm3")] == 300.0
        assert values[(20, REFERENCE, "productivity_mw_per_m3s")] == 1.5
        assert values[(30, COMPARED, "generation_mw")] == 60.0
        assert {(v.entity_id, v.side, v.bus) for v in one_sided} == {
            (20, REFERENCE, 1),
            (30, COMPARED, 2),
        }

    def test_a_value_one_side_lacks_for_a_pair_is_unmatched(self) -> None:
        results, _, unmatched = _aligned_result_comparisons(self._aligned())

        assert "spillage_m3s" not in {r.variable for r in results}
        assert [(v.entity_id, v.side, v.variable, v.value) for v in unmatched] == [
            (10, REFERENCE, "spillage_m3s", 0.0)
        ]


@pytest.mark.parametrize("side", [REFERENCE, COMPARED])
def test_a_nan_on_one_side_of_a_pair_leaves_the_other_value_unmatched_once(
    side: str,
) -> None:
    fixture = _aligned_fixture()
    frame, column = (
        ("source_hydro", "geracao_MW")
        if side == REFERENCE
        else ("novomodelo_hydro", "generation_mw")
    )
    with_nan = getattr(fixture, frame).with_columns(
        pl.when(pl.col("entity_id") == 10)
        .then(float("nan"))
        .otherwise(pl.col(column))
        .alias(column)
    )

    results, _, unmatched = _aligned_result_comparisons(
        dataclasses.replace(fixture, **{frame: with_nan})
    )

    assert [r.newave_code for r in results if r.variable == "generation_mw"] == [20, 5]
    assert [
        (v.entity_id, v.side)
        for v in unmatched
        if (v.entity_type, v.variable) == ("hydro", "generation_mw")
    ] == [(10, COMPARED if side == REFERENCE else REFERENCE)]


class TestGnlThermalGeneration:
    def test_plants_the_thermal_table_lacks_come_from_the_gnl_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def table(codes: list[int], values: list[float]) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "estagio": [1] * len(codes),
                    "cenario": [1] * len(codes),
                    "codigo_usina": codes,
                    "geracao_MW": values,
                }
            )

        results = "novomodelo_bridge.comparators.decomp.results"
        monkeypatch.setattr(
            f"{results}.read_dec_oper_usit", lambda *_: table([10], [5.0])
        )
        # Plant 10 is also in the GNL table: its dec_oper_usit row is the one kept.
        monkeypatch.setattr(
            f"{results}.read_dec_oper_gnl",
            lambda *_: table([10, 86], [999.0, 7.0]),
        )

        frame, unmapped = _thermal_side(tmp_path, {10: 10, 86: 86}, gnl_codes=[10, 86])

        assert unmapped == []
        assert dict(zip(frame["entity_id"], frame["geracao_MW"], strict=True)) == {
            10: 5.0,
            86: 7.0,
        }


class TestVerbatimReadFields:
    def test_hydro_frames_keep_every_plant_and_a_paired_bus_takes_its_label(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        readers = "novomodelo_bridge.comparators.decomp.results.novomodelo_readers"
        frame = pl.DataFrame({"entity_id": [10, 50], "stage_id": [0, 0]})
        for name in (
            "read_novomodelo_bus_percentiles",
            "read_novomodelo_convergence",
            "read_novomodelo_bus_aggregates",
            "read_novomodelo_thermal_means",
            "read_novomodelo_line_percentiles",
            "read_novomodelo_thermal_percentiles",
        ):
            monkeypatch.setattr(f"{readers}.{name}", lambda *_: pl.DataFrame())
        monkeypatch.setattr(f"{readers}.read_novomodelo_hydro_means", lambda *_: frame)
        monkeypatch.setattr(
            f"{readers}.read_novomodelo_bus_metadata",
            lambda *_: {1: {"name": "CASE NAME"}},
        )
        results = "novomodelo_bridge.comparators.decomp.results"
        monkeypatch.setattr(
            f"{results}._novomodelo_hydro_percentiles", lambda *_: frame
        )
        monkeypatch.setattr(
            f"{results}.read_novomodelo_plant_bounds",
            lambda *_: SimpleNamespace(hydro=frame, thermal=pl.DataFrame()),
        )

        fields = _verbatim_read_fields(tmp_path, tmp_path, bus_labels={1: "SE"})

        for key in ("novomodelo_hydro_means", "hydro", "novomodelo_hydro_bounds"):
            assert fields[key]["entity_id"].to_list() == [10, 50], key
        assert fields["novomodelo_bus_meta"] == {1: {"name": "SE"}}
