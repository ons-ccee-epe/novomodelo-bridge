"""Evaporation comparison tests for ``comparators.decomp.results``.

Covers hm³ -> m³/s stage-hours conversion, Novomodelo stage-hours lookup, the
source-model evaporated-volume side, the full evaporation result-comparison
reconciliation, and the Hydro Plant Detail tab's ``evaporation_m3s`` rows in
``build_decomp_dataset``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import polars as pl
import pytest

from novomodelo_bridge.comparators.code_alignment import (
    COMPARED,
    REFERENCE,
    Alignment,
    CodedEntity,
    align_by_code,
)
from novomodelo_bridge.comparators.decomp.results import (
    _AlignedDecompFrames,
    _evap_side,
    _evaporation_result_comparisons,
    _hm3_to_m3s,
    _novomodelo_stage_hours,
    build_decomp_dataset,
)
from novomodelo_bridge.comparators.report_builder import build_comparison_report
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.units import C_M3S2HM3, HM3_PER_M3S_HOUR, MEAN_MONTH_HOURS
from tests.comparators.conftest import (
    _aligned_fixture,
    _extract_tab_content,
    _patch_aligned_frames,
    _patch_shared_case,
    _ree_id_map,
)


def _hydros(
    reference: tuple[int, ...] = (10, 20), compared: tuple[int, ...] = (10, 20)
) -> Alignment:
    names = {10: "A", 20: "B"}
    return align_by_code(
        "hydro",
        [CodedEntity(code, names[code]) for code in reference],
        [CodedEntity(code, names[code]) for code in compared],
    )


#: The warning every evaporation comparison with paired rows carries.
_CALENDAR_CONVENTION = "decomp-evaporation-calendar-convention"


def _write_stages_json(case_dir: Path, stage_hours: dict[int, list[float]]) -> Path:
    """Write a minimal ``stages.json`` -- *stage_hours* maps
    ``stage_id -> [block_hours, ...]``. Mirrors ``test_novomodelo_readers.py``'s
    own ``_write_stages_json`` helper shape, duplicated locally rather than
    imported so this file keeps no cross-test-module dependency."""
    data = {
        "stages": [
            {
                "id": stage_id,
                "blocks": [
                    {"id": bid, "hours": hours} for bid, hours in enumerate(block_hours)
                ],
            }
            for stage_id, block_hours in stage_hours.items()
        ]
    }
    path = case_dir / "stages.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestHm3ToM3s:
    """`_hm3_to_m3s`: hm³ (stage volume) -> m³/s (mean flow), driven by the
    stage's own hours."""

    def test_matches_the_fixed_monthly_factor_over_a_mean_month(self) -> None:
        """1 m³/s sustained over a mean month deposits exactly
        ``core.units.C_M3S2HM3`` hm³; converting that volume back over the
        same hours must recover 1.0 m³/s exactly."""
        assert _hm3_to_m3s(C_M3S2HM3, MEAN_MONTH_HOURS) == pytest.approx(1.0)

    def test_sub_monthly_stage_uses_its_own_hours_not_730(self) -> None:
        """A 168h (weekly) DECOMP stage: 1 m³/s deposits
        168 * 3600 / 1e6 = 0.6048 hm³ over that stage -- converting back at
        the stage's own 168h must recover 1.0 m³/s, not the ~0.23 m³/s a
        (wrong) fixed 730h monthly divisor would yield."""
        assert _hm3_to_m3s(0.6048, 168.0) == pytest.approx(1.0)
        assert _hm3_to_m3s(0.6048, 730.0) == pytest.approx(168.0 / 730.0)

    def test_hour_factor_matches_the_converter_side_monthly_constant(self) -> None:
        """`core.units.HM3_PER_M3S_HOUR` over a mean month reproduces
        ``core.units.C_M3S2HM3`` -- the same physical relationship,
        generalized from the fixed monthly constant to any stage's own
        hours."""
        assert HM3_PER_M3S_HOUR * MEAN_MONTH_HOURS == pytest.approx(C_M3S2HM3)


class TestNovomodeloStageHours:
    """`_novomodelo_stage_hours`: per-stage total hours from the Novomodelo case's own
    ``stages.json``, via `novomodelo_readers._load_block_hours`."""

    def test_sums_block_hours_per_stage(self, tmp_path: Path) -> None:
        _write_stages_json(tmp_path, {0: [24.0, 144.0], 1: [168.0]})

        hours = _novomodelo_stage_hours(tmp_path)

        assert hours == {0: pytest.approx(168.0), 1: pytest.approx(168.0)}

    def test_no_stages_json_returns_empty_dict(self, tmp_path: Path) -> None:
        assert _novomodelo_stage_hours(tmp_path) == {}


def _evap_dec_oper_evap_fixture() -> pl.DataFrame:
    """One stage (``estagio=1``), two nodes, two plants (codes 10, 20): the
    scenario mean is ``1.2 hm³`` for plant 10 and ``2.2 hm³`` for plant 20,
    deliberately not round numbers so the hm³ -> m³/s conversion is
    hand-checkable rather than trivially exact."""
    return pl.DataFrame(
        {
            "estagio": [1, 1, 1, 1],
            "no": [1, 2, 1, 2],
            "cenario": [1, 1, 1, 1],
            "codigo_usina": [10, 10, 20, 20],
            "nome_usina": ["A", "A", "B", "B"],
            "evaporacao_calculada_hm3": [1.0, 1.4, 2.0, 2.4],
        }
    )


def _evap_aligned_fixture() -> _AlignedDecompFrames:
    """``_aligned_fixture()`` with its ``novomodelo_hydro`` extended to carry
    ``evaporation_m3s`` -- the base fixture only carries the
    ``_HYDRO_VARIABLES`` columns. Plant 10 = 2.5 m³/s, plant 20 = 3.0 m³/s."""
    base = _aligned_fixture()
    return dataclasses.replace(
        base,
        novomodelo_hydro=base.novomodelo_hydro.with_columns(
            pl.Series("evaporation_m3s", [2.5, 3.0])
        ),
    )


def _patch_evap_sources(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stage_hours: dict[int, list[float]] | None = None,
) -> None:
    """Wire ``read_dec_oper_evap`` (outside ``_read_aligned_frames``) to
    :func:`_evap_dec_oper_evap_fixture`, and ``_novomodelo_stage_hours`` to a
    fixed one-stage 168h lookup unless *stage_hours* overrides it."""
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
        lambda *_a, **_k: _evap_dec_oper_evap_fixture(),
    )
    hours = {0: 168.0} if stage_hours is None else stage_hours
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results._novomodelo_stage_hours",
        lambda *_a, **_k: hours,
    )


class TestEvapSide:
    """`_evap_side`: the source model's per-(hydro, stage) evaporated volume,
    scenario-averaged and mapped onto Novomodelo ids -- mirrors `_hydro_side`'s
    own fold exactly."""

    def test_scenario_means_and_maps_to_novomodelo_ids(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture(),
        )

        frame, unmapped = _evap_side(tmp_path, {10: 10, 20: 20})

        assert unmapped == []
        by_id = {
            int(row["entity_id"]): row["evaporacao_calculada_hm3"]
            for row in frame.iter_rows(named=True)
        }
        assert by_id == {10: pytest.approx(1.2), 20: pytest.approx(2.2)}
        assert frame["stage_id"].unique().to_list() == [0]

    def test_unmapped_code_is_reported_not_dropped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture(),
        )

        frame, unmapped = _evap_side(tmp_path, {10: 10})  # code 20 unmapped

        assert unmapped == [20]
        assert frame["entity_id"].to_list() == [10]

    def test_missing_table_raises(self, tmp_path: Path) -> None:
        """``read_dec_oper_evap`` unmocked against a bare ``tmp_path`` raises
        -- the caller (``_evaporation_result_comparisons``) is what degrades
        this to an absent evaporation section, not this helper."""
        with pytest.raises(FileNotFoundError):
            _evap_side(tmp_path, {10: 10})


class TestEvaporationResultComparisons:
    """`_evaporation_result_comparisons`: the full evaporation reconciliation
    -- scenario-averaged source-model volume converted to m³/s via the
    stage's own hours, joined against Novomodelo's ``evaporation_m3s``, with a
    one-sided plant excluded from the pairing and counted rather than
    silently dropped."""

    def test_paired_rows_use_the_stage_hours_conversion(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_evap_sources(monkeypatch)

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros(),
            )

        assert one_sided == unmatched == []
        [convention] = collected
        assert convention.code == _CALENDAR_CONVENTION
        assert convention.severity is Severity.WARNING
        by_id = {r.novomodelo_id: r for r in results}
        assert set(by_id) == {10, 20}

        for r in results:
            assert r.entity_type == "hydro"
            assert r.variable == "evaporation_m3s"

        # Plant 10: scenario-mean 1.2 hm³ over a 168h stage.
        assert by_id[10].newave_code == 10
        assert by_id[10].newave_value == pytest.approx(_hm3_to_m3s(1.2, 168.0))
        assert by_id[10].novomodelo_value == pytest.approx(2.5)
        # Plant 20: scenario-mean 2.2 hm³ over the same stage.
        assert by_id[20].newave_code == 20
        assert by_id[20].newave_value == pytest.approx(_hm3_to_m3s(2.2, 168.0))
        assert by_id[20].novomodelo_value == pytest.approx(3.0)

    def test_plant_present_only_on_novomodelo_side_excluded_and_counted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A hydro present in Novomodelo's ``evaporation_m3s`` but absent from
        the source model's own evaporation table is excluded from the paired
        comparison and counted."""
        # Source model reports evaporation for plant 10 (novomodelo id 10) only.
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture().filter(
                pl.col("codigo_usina") == 10
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results._novomodelo_stage_hours",
            lambda *_a, **_k: {0: 168.0},
        )

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,  # carries ids 10 AND 20
                _hydros(),
            )

        assert [r.novomodelo_id for r in results] == [10]
        assert one_sided == []
        assert [(v.entity_id, v.side, v.value) for v in unmatched] == [
            (20, COMPARED, 3.0)
        ]
        assert [d.code for d in collected] == [
            "evaporation-plant-one-sided",
            _CALENDAR_CONVENTION,
        ]
        assert collected[0].table is not None
        assert collected[0].table.rows == [[20, "B", "run output"]]

    def test_a_plant_the_alignment_leaves_out_contributes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An ``NW`` plant is on neither side of the alignment."""
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture().filter(
                pl.col("codigo_usina") == 10
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results._novomodelo_stage_hours",
            lambda *_a, **_k: {0: 168.0},
        )

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros((10,), (10,)),
            )

        assert [r.novomodelo_id for r in results] == [10]
        assert one_sided == unmatched == []
        assert [d.code for d in collected] == [_CALENDAR_CONVENTION]

    @pytest.mark.parametrize(
        ("reference", "compared", "side", "value"),
        [
            ((10, 20), (10,), REFERENCE, _hm3_to_m3s(2.2, 168.0)),
            ((10,), (10, 20), COMPARED, 3.0),
        ],
    )
    def test_a_plant_only_one_side_has_keeps_its_side_values(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        reference: tuple[int, ...],
        compared: tuple[int, ...],
        side: str,
        value: float,
    ) -> None:
        _patch_evap_sources(monkeypatch)

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros(reference, compared),
            )

        assert [r.novomodelo_id for r in results] == [10]
        assert [(v.entity_id, v.side) for v in one_sided] == [(20, side)]
        assert one_sided[0].value == pytest.approx(value)
        assert unmatched == []
        assert [d.code for d in collected] == [_CALENDAR_CONVENTION]

    def test_plant_present_only_on_source_side_excluded_and_counted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """AC (reverse direction): a hydro present in the source model's own
        evaporation table but absent from Novomodelo's ``evaporation_m3s`` is
        excluded from the paired comparison and counted."""
        _patch_evap_sources(monkeypatch)
        # Novomodelo reports evaporation_m3s for plant 10 only.
        novomodelo_hydro = _evap_aligned_fixture().novomodelo_hydro.filter(
            pl.col("entity_id") == 10
        )

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path, tmp_path, novomodelo_hydro, _hydros()
            )

        assert [r.novomodelo_id for r in results] == [10]
        assert [(v.entity_id, v.side) for v in unmatched] == [(20, REFERENCE)]
        assert [d.code for d in collected] == [
            "evaporation-plant-one-sided",
            _CALENDAR_CONVENTION,
        ]

    def test_no_source_evaporation_table_degrades_to_no_rows_without_a_note(
        self, tmp_path: Path
    ) -> None:
        """``read_dec_oper_evap`` left unmocked -> raises ``FileNotFoundError``
        -- DECOMP may leave the file out of a deck with no evaporating plant,
        so its absence is no finding."""
        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros(),
            )

        assert results == one_sided == unmatched == []
        assert collected == []

    def test_unreadable_source_evaporation_table_is_reported_and_degrades_to_no_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def _boom(*_args: object, **_kwargs: object) -> pl.DataFrame:
            raise ValueError("dec_oper_evap.csv parsed empty")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap", _boom
        )

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros(),
            )

        assert results == one_sided == unmatched == []
        assert [(d.code, d.title) for d in collected] == [
            ("report-file-unreadable", "dec_oper_evap.csv could not be read")
        ]

    def test_no_evaporation_m3s_column_on_novomodelo_side_degrades_to_no_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_evap_sources(monkeypatch)

        results, one_sided, unmatched = _evaporation_result_comparisons(
            tmp_path,
            tmp_path,
            _aligned_fixture().novomodelo_hydro,  # no evaporation_m3s column
            _hydros(),
        )

        assert results == one_sided == unmatched == []

    def test_no_stage_hours_available_degrades_to_no_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No ``stages.json`` reconciliation denominator -- degrades
        gracefully rather than raising or fabricating a divisor."""
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results._novomodelo_stage_hours",
            lambda *_a, **_k: {},
        )

        with dx.collect() as collected:
            results, one_sided, unmatched = _evaporation_result_comparisons(
                tmp_path,
                tmp_path,
                _evap_aligned_fixture().novomodelo_hydro,
                _hydros(),
            )

        assert results == one_sided == unmatched == []
        assert collected == []


class TestBuildDecompDatasetEvaporation:
    """Fills ``results`` with per-(hydro, stage)
    ``evaporation_m3s`` rows."""

    def test_no_deck_no_evaporation_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A bare ``tmp_path`` deck has no evaporation table: no rows, no
        exception."""
        _patch_aligned_frames(monkeypatch, _aligned_fixture())

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        evap_rows = dataset.tidy.filter(
            (pl.col("entity_type") == "hydro")
            & (pl.col("variable") == "evaporation_m3s")
        )
        assert evap_rows.is_empty()
        build_comparison_report(dataset)  # must not raise

    def test_both_sides_present_tidy_carries_evaporation_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``tidy`` has ``entity_type=="hydro"``/
        ``variable=="evaporation_m3s"`` rows with ``source`` in
        {"newave", "novomodelo"}, and ``dataset.summary`` includes the
        ``evaporation_m3s`` variable."""
        _patch_aligned_frames(monkeypatch, _evap_aligned_fixture())
        _patch_shared_case(monkeypatch, id_map=_ree_id_map())
        _patch_evap_sources(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        evap_rows = dataset.tidy.filter(
            (pl.col("entity_type") == "hydro")
            & (pl.col("variable") == "evaporation_m3s")
        )
        assert set(evap_rows["source"].unique().to_list()) == {"newave", "novomodelo"}
        assert evap_rows.height == 4  # 2 plants * 2 sources

        summary_vars = set(dataset.summary["variable"].to_list())
        assert "evaporation_m3s" in summary_vars

    def test_a_value_one_side_lacks_for_a_pair_is_kept_as_unmatched(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _evap_aligned_fixture())
        _patch_shared_case(monkeypatch, id_map=_ree_id_map())
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_evap",
            lambda *_a, **_k: _evap_dec_oper_evap_fixture().filter(
                pl.col("codigo_usina") == 10
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results._novomodelo_stage_hours",
            lambda *_a, **_k: {0: 168.0},
        )

        dataset = build_decomp_dataset(tmp_path, tmp_path)

        assert [
            (v.entity_id, v.side)
            for v in dataset.render.unmatched
            if v.variable == "evaporation_m3s"
        ] == [(20, COMPARED)]

    def test_hydro_plant_detail_tab_carries_evaporation_content(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``build_comparison_report(dataset)`` renders the Hydro Plant
        Details tab's ``evaporation_m3s`` panel content -- the exact token
        ``report_builder._HYDRO_VARIABLES`` already wires into that tab, so no
        new chart is required."""
        _patch_aligned_frames(monkeypatch, _evap_aligned_fixture())
        _patch_shared_case(monkeypatch, id_map=_ree_id_map())
        _patch_evap_sources(monkeypatch)

        dataset = build_decomp_dataset(tmp_path, tmp_path)
        html = build_comparison_report(dataset)

        assert 'id="tab-hydro-detail"' in html
        detail_tab = _extract_tab_content(html, "tab-hydro-detail")
        # The per-plant JSON payload's evaporation_m3s series is non-empty
        # for the one stage both fixture plants carry it at (compact JSON,
        # no spaces -- see ``ui.html.json_for_script``).
        assert '"evaporation_m3s_stages":[0]' in detail_tab
