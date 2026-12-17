"""Tests for the boundary FCF importer orchestration
(``fcf/importer.py::import_boundary_fcf``).

Synthetic fixtures only: no deck, no novomodelo binary.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.converters.anticipated import (
    GnlCommitment,
    GnlCommitmentModel,
    GnlStageCommitment,
    GnlThermal,
)
from novomodelo_bridge.decomp.fcf.cortes import BoundaryCuts, summarize_cut_families
from novomodelo_bridge.decomp.fcf.coupling import (
    BorrowedOwner,
    CouplingResolution,
    lag_months,
)
from novomodelo_bridge.decomp.fcf.importer import (
    _DeckCoupling,
    _emit_coupling_diagnostics,
    _emit_import_diagnostics,
    _emit_transit_pricing,
    _emit_unpriced_filling_storage,
    _gnl_targets_from,
    _plan_gnl_ring,
    _priced_lag_months,
    import_boundary_fcf,
)
from novomodelo_bridge.decomp.fcf.mapper import (
    DroppedTerm,
    GnlCommandedDelivery,
    GnlDeliveryMonth,
    GnlDroppedTerm,
    GnlRingPlan,
    GnlThermalTarget,
    HydroCoupling,
    MappingResult,
    TransitPricing,
    month_key,
)
from novomodelo_bridge.decomp.temporal import OperativeStage
from tests._fcf_fixtures import (
    make_boundary_cuts,
    make_cortes_header,
    make_cut_record,
    make_id_map,
    make_manifest,
    make_mapped_cut,
    make_slot,
    pack_boundary_cuts,
    pack_mapped_cuts,
)
from tests.conftest import fc_register_line, make_decomp_case, make_decomp_files

_MAY = month_key(2026, 5)
_JUNE = month_key(2026, 6)


def _no_coupling() -> _DeckCoupling:
    return _DeckCoupling(
        cut=(2026, 4),
        resolution=CouplingResolution((), (), ()),
        inflow_lag_offsets={},
        source_only_inflows={},
        couplings=(),
        gnl_plan=None,
        names={},
        unseeded_lag_months=(),
    )


def _storage_only_mapping() -> MappingResult:
    return MappingResult(
        cuts=pack_mapped_cuts((make_mapped_cut(coefficients=(1.5,), intercept=10.0),)),
        dropped=(),
    )


def test_emit_import_diagnostics_reports_family_summary_and_dropped_plants() -> None:
    cuts = make_boundary_cuts((1,), (make_cut_record(pi_varm=(1.5,), rhs=10.0),))
    mapping = MappingResult(
        cuts=pack_mapped_cuts((make_mapped_cut(coefficients=(1.5,), intercept=10.0),)),
        dropped=(
            DroppedTerm(plant_code=20, beta=0.4, inflow_folded=True),
            DroppedTerm(plant_code=30, beta=0.7),
        ),
    )

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts, mapping, summary=summarize_cut_families(cuts), names={20: "PLANT 20"}
        )

    by_code = {diagnostic.code: diagnostic for diagnostic in sink}
    assert set(by_code) == {
        "boundary-fcf-cut-family-summary",
        "boundary-fcf-source-only-plants-dropped",
    }
    assert all(diagnostic.severity is dx.Severity.INFO for diagnostic in sink)
    dropped = by_code["boundary-fcf-source-only-plants-dropped"]
    assert dropped.table is not None
    assert dropped.table.rows == [[20, "PLANT 20", 0.4, "yes"], [30, "", 0.7, "no"]]

    family = by_code["boundary-fcf-cut-family-summary"]
    summary = summarize_cut_families(cuts)
    assert str(summary.n_active_cuts) in family.title
    assert any(str(summary.lag_nonzero_by_depth) in note for note in family.notes)


def test_emit_import_diagnostics_without_drops_or_plan_reports_only_the_summary() -> (
    None
):
    cuts = make_boundary_cuts((1,), (make_cut_record(pi_varm=(1.5,), rhs=10.0),))

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts,
            _storage_only_mapping(),
            summary=summarize_cut_families(cuts),
            names={},
        )

    assert [diagnostic.code for diagnostic in sink] == [
        "boundary-fcf-cut-family-summary"
    ]


def test_import_boundary_fcf_no_cut_files_is_noop(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    case = make_decomp_case(tmp_path)

    with dx.collect() as found:
        result = import_boundary_fcf(
            case_dir,
            case,
            work_dir=tmp_path / "work",
            cost_scale_factor=1.0,
        )

    assert result is None
    assert not (case_dir / "boundary").exists()
    assert [d.code for d in found] == ["boundary-fcf-cut-files-absent"]


def test_import_boundary_fcf_cut_files_the_fc_records_name_but_lacks_warns(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    dadger = tmp_path / "dadger.rv0"
    dadger.write_text(fc_register_line("NEWV21", "cortesh.dat"), encoding="latin-1")
    files = make_decomp_files(tmp_path, dadger=dadger)

    with dx.collect() as found:
        result = import_boundary_fcf(
            case_dir,
            make_decomp_case(files),
            work_dir=tmp_path / "work",
            cost_scale_factor=1.0,
        )

    assert result is None
    assert not (case_dir / "boundary").exists()
    assert [(d.code, d.severity) for d in found] == [
        ("boundary-fcf-cut-files-missing", dx.Severity.WARNING)
    ]


# ---------------------------------------------------------------------------
# Payload threading: the bootstrap manifest's node/graph-stage/priced-date
# identity reaches `build_stage_cuts_payload`, while `config.json`'s
# `policy.boundary` stays the date-driven `{"path": "boundary"}` block.
# ---------------------------------------------------------------------------


def _stub_import_seams(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_cuts: BoundaryCuts,
    *,
    graph_stage_id: int,
) -> tuple[DecompCase, list[dict[str, object]]]:
    """Stub every deck, cut-reader and novomodelo seam; return the case and a spy
    on the payload builder's keyword arguments."""
    monkeypatch.setitem(
        sys.modules, "novomodelo", SimpleNamespace(__version__="0.13.0")
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.Cortesh",
        SimpleNamespace(read=lambda _path: object()),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.read_cortes",
        lambda *_args, **_kwargs: fake_cuts,
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.ensure_writer_binding", lambda: None
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer._read_deck_coupling",
        lambda *_args: _no_coupling(),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.bootstrap_terminal_manifest",
        lambda *_args, **_kwargs: make_manifest(
            [make_slot(0, 0, 0)],
            node_id=0,
            graph_stage_id=graph_stage_id,
            priced_state_date=20_261_101,
        ),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.map_boundary_cuts",
        lambda *_args, **_kwargs: _storage_only_mapping(),
    )
    calls: list[dict[str, object]] = []

    def _spy_build_stage_cuts_payload(
        *_args: object, **kwargs: object
    ) -> dict[str, object]:
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.build_stage_cuts_payload",
        _spy_build_stage_cuts_payload,
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer.write_boundary_checkpoint",
        lambda *_args, **_kwargs: None,
    )

    files = make_decomp_files(
        tmp_path,
        cortesh=tmp_path / "deck" / "cortesh.dat",
        cortes=tmp_path / "deck" / "cortes-010.dat",
    )
    case = make_decomp_case(
        files, dadger=object(), id_map=make_id_map(()), hidr=object(), calendar=[]
    )
    return case, calls


def _boundary_stage_4_cuts() -> BoundaryCuts:
    return make_boundary_cuts(
        plant_codes=(1,),
        records=(make_cut_record(pi_varm=(1.5,), rhs=10.0, forward_pass_index=0),),
        boundary_stage=4,
    )


def test_import_boundary_fcf_threads_node_and_graph_stage_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    case, calls = _stub_import_seams(
        monkeypatch, tmp_path, _boundary_stage_4_cuts(), graph_stage_id=4
    )

    import_boundary_fcf(
        case_dir,
        case,
        work_dir=tmp_path / "work",
        cost_scale_factor=1.0,
        config={},
    )

    assert calls == [
        {
            "stage_id": 4,
            "cost_scale_factor": 1.0,
            "node_id": 0,
            "graph_stage_id": 4,
            "priced_state_date": 20_261_101,
        }
    ]


def test_import_boundary_fcf_graph_stage_id_distinct_from_boundary_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest's 0-based pool identity and the cut file's calendar stage
    are different axes; the config block carries neither."""
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    case, calls = _stub_import_seams(
        monkeypatch, tmp_path, _boundary_stage_4_cuts(), graph_stage_id=3
    )
    config: dict[str, object] = {}

    import_boundary_fcf(
        case_dir,
        case,
        work_dir=tmp_path / "work",
        cost_scale_factor=1.0,
        config=config,
    )

    assert calls[0]["stage_id"] == 4
    assert calls[0]["graph_stage_id"] == 3
    policy = config["policy"]
    assert isinstance(policy, dict)
    assert policy["boundary"] == {"path": "boundary"}


# ---------------------------------------------------------------------------
# GNL ring plan.
# ---------------------------------------------------------------------------


def _make_gnl_thermal(code: int, submarket_code: int) -> GnlThermal:
    return GnlThermal(code=code, name=f"GNL-{code}", submarket_code=submarket_code)


def _make_gnl_model(
    thermals: tuple[GnlThermal, ...],
    *,
    commitments: dict[int, GnlCommitment] | None = None,
    weeks_per_month: dict[int, int] | None = None,
) -> GnlCommitmentModel:
    return GnlCommitmentModel(
        thermals=thermals,
        commitments=commitments or {},
        weeks_per_month=weeks_per_month or {},
        nl_lag_months={},
        tg=pd.DataFrame(),
    )


def test_gnl_targets_from_maps_codes_to_ids() -> None:
    """Ids ascend with code: code 86 -> 94 (SE), code 224 -> 95 (NE)."""
    model = _make_gnl_model((_make_gnl_thermal(86, 1), _make_gnl_thermal(224, 3)))
    thermals_doc = {
        "thermals": [
            {"id": 1, "name": "not-gnl"},
            {"id": 94, "name": "GNL-86", "anticipated_config": {}},
            {"id": 95, "name": "GNL-224", "anticipated_config": {}},
        ]
    }

    assert _gnl_targets_from(model, thermals_doc) == (
        GnlThermalTarget(thermal_id=94, submercado=1),
        GnlThermalTarget(thermal_id=95, submercado=3),
    )


def test_gnl_targets_from_count_mismatch_raises() -> None:
    model = _make_gnl_model((_make_gnl_thermal(86, 1), _make_gnl_thermal(224, 3)))
    thermals_doc = {
        "thermals": [
            {"id": 94, "anticipated_config": {}},
            {"id": 95, "anticipated_config": {}},
            {"id": 96, "anticipated_config": {}},
        ]
    }

    with pytest.raises(ValueError, match="GNL fleet must match exactly"):
        _gnl_targets_from(model, thermals_doc)


def _stage(index: int, start: date, end: date) -> OperativeStage:
    return OperativeStage(
        index=index,
        start_date=start,
        end_date=end,
        season_id=start.month - 1,
        block_hours=((end - start).days * 24.0,),
    )


#: The ``mar-26-rv2`` calendar shape: three weeks, then the rest of April.
_CALENDAR = (
    _stage(0, date(2026, 3, 14), date(2026, 3, 21)),
    _stage(1, date(2026, 3, 21), date(2026, 3, 28)),
    _stage(2, date(2026, 3, 28), date(2026, 4, 4)),
    _stage(3, date(2026, 4, 4), date(2026, 5, 1)),
)


def _gl_week(
    estagio: int, start: date, block_mw: tuple[float, ...]
) -> GnlStageCommitment:
    return GnlStageCommitment(
        estagio=estagio,
        start_date=start,
        committed_mw=0.0,
        hours=0.0,
        block_mw=block_mw,
    )


def test_plan_gnl_ring_prices_the_months_after_the_cut() -> None:
    model = _make_gnl_model(
        (_make_gnl_thermal(86, 1),), weeks_per_month={1: 3, 2: 4, 3: 5}
    )
    fractions = {(2026, 5): (0.2, 0.3, 0.5), (2026, 6): (0.25, 0.25, 0.5)}

    plan = _plan_gnl_ring(
        model, (GnlThermalTarget(94, 1),), fractions, (2026, 4), 2, _CALENDAR
    )

    assert plan.months == {
        _MAY: GnlDeliveryMonth(1, (0.2, 0.3, 0.5)),
        _JUNE: GnlDeliveryMonth(2, (0.25, 0.25, 0.5)),
    }
    # `gs` books five weeks to May, the last one starting 2026-05-30.
    assert plan.week_months[20260530] == _MAY
    assert plan.week_months[20260502] == _MAY
    assert 20260606 not in plan.week_months


def test_plan_gnl_ring_leaves_out_a_month_without_patamar_shares() -> None:
    model = _make_gnl_model((_make_gnl_thermal(86, 1),))

    plan = _plan_gnl_ring(
        model,
        (GnlThermalTarget(94, 1),),
        {(2026, 5): (1.0, 0.0, 0.0)},
        (2026, 4),
        2,
        _CALENDAR,
    )

    assert set(plan.months) == {_MAY}


def test_plan_gnl_ring_folds_only_nonzero_commanded_weeks() -> None:
    """The horizon stub and a 0 MW week carry nothing; a dispatched week does."""
    commitment = GnlCommitment(
        code=86,
        stages=(
            _gl_week(1, date(2026, 3, 14), (100.0, 100.0, 100.0)),
            _gl_week(8, date(2026, 5, 2), (0.0, 0.0, 0.0)),
            _gl_week(9, date(2026, 5, 9), (500.0, 500.0, 0.0)),
        ),
    )
    model = _make_gnl_model(
        (_make_gnl_thermal(86, 1),),
        commitments={86: commitment},
        weeks_per_month={1: 3, 2: 4, 3: 5},
    )

    plan = _plan_gnl_ring(
        model,
        (GnlThermalTarget(94, 1),),
        {(2026, 5): (0.2, 0.3, 0.5)},
        (2026, 4),
        2,
        _CALENDAR,
    )

    assert plan.commanded == (
        GnlCommandedDelivery(1, _MAY, (500.0, 500.0, 0.0), 168.0),
    )


#: A later revision's calendar: four October weeks, then November to 2026-12-01.
_REVISION_CALENDAR = (
    *(
        _stage(
            i,
            date(2026, 10, 10) + timedelta(weeks=i),
            date(2026, 10, 17) + timedelta(weeks=i),
        )
        for i in range(4)
    ),
    _stage(4, date(2026, 11, 7), date(2026, 12, 1)),
)


def test_plan_gnl_ring_folds_the_week_straddling_the_horizon_over_its_clipped_span() -> (
    None
):
    """`gs` books week 8 (2026-11-28) to December; it is held from the horizon."""
    commitment = GnlCommitment(
        code=86,
        stages=(
            _gl_week(7, date(2026, 11, 21), (0.0, 0.0, 0.0)),
            _gl_week(8, date(2026, 11, 28), (300.0, 100.0, 0.0)),
            _gl_week(9, date(2026, 12, 5), (0.0, 0.0, 0.0)),
        ),
    )
    model = _make_gnl_model(
        (_make_gnl_thermal(86, 1),),
        commitments={86: commitment},
        weeks_per_month={1: 4, 2: 3, 3: 6},
    )

    plan = _plan_gnl_ring(
        model,
        (GnlThermalTarget(94, 1),),
        {(2026, 12): (0.2, 0.3, 0.5)},
        (2026, 11),
        2,
        _REVISION_CALENDAR,
    )

    assert plan.commanded == (
        GnlCommandedDelivery(1, month_key(2026, 12), (300.0, 100.0, 0.0), 96.0),
    )


# ---------------------------------------------------------------------------
# GNL deviation diagnostic.
# ---------------------------------------------------------------------------


def _gnl_row(width: int, nonzero: dict[int, float]) -> tuple[float, ...]:
    row = [0.0] * width
    for column, value in nonzero.items():
        row[column] = value
    return tuple(row)


def _june_lag_2_plan(*targets: GnlThermalTarget) -> GnlRingPlan:
    return GnlRingPlan(
        targets=targets or (GnlThermalTarget(94, 1),),
        months={_JUNE: GnlDeliveryMonth(2, (0.25, 0.25, 0.5))},
    )


def _one_submercado_cuts(pi_gnl: tuple[float, ...]) -> BoundaryCuts:
    header = make_cortes_header(
        (), lag_maximo_gnl=2, n_patamares=3, submercado_codes=(1,)
    )
    record = make_cut_record(pi_varm=(), pi_gnl=pi_gnl, rhs=5.0)
    return pack_boundary_cuts(header, (record,))


def test_emit_import_diagnostics_gnl_deviation_reports_the_patamar_spread() -> None:
    # col(1, p, 2) = (p - 1) * 2 + 1 -> 1, 3, 5 with P = 3, L = 2.
    cuts = _one_submercado_cuts(_gnl_row(6, {1: 0.1, 3: 0.2, 5: 0.3}))

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts,
            _storage_only_mapping(),
            _june_lag_2_plan(),
            summary=summarize_cut_families(cuts),
            names={},
        )

    deviation = next(
        d for d in sink if d.code == "boundary-fcf-gnl-anticipated-deviation"
    )
    assert deviation.severity is dx.Severity.WARNING
    assert deviation.remediation is None
    assert deviation.table is not None
    assert deviation.table.columns == [
        "Submarket",
        "Lag",
        "Σ pi_gnl (carried)",
        "Patamar spread (%)",
    ]
    (row,) = deviation.table.rows
    assert row[:2] == [1, 2]
    assert row[2] == pytest.approx(0.6)
    assert row[3] == pytest.approx(100 * (0.3 - 0.1) / 0.6, abs=1e-2)
    assert "reach no delivery window" not in deviation.summary
    assert deviation.notes == [
        "The largest relative spread leaves out groups carrying less than 0.1% "
        "of the largest |Σ pi_gnl|."
    ]


def test_emit_import_diagnostics_gnl_deviation_gated_off_without_plan() -> None:
    cuts = _one_submercado_cuts(_gnl_row(6, {1: 0.1}))

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts,
            _storage_only_mapping(),
            summary=summarize_cut_families(cuts),
            names={},
        )

    assert [d.code for d in sink] == ["boundary-fcf-cut-family-summary"]


def test_emit_import_diagnostics_gnl_deviation_lists_every_dropped_term() -> None:
    cuts = _one_submercado_cuts(_gnl_row(6, {1: 0.1, 3: 0.2, 5: 0.3}))
    mapping = MappingResult(
        cuts=pack_mapped_cuts((make_mapped_cut(coefficients=(0.0,), intercept=0.0),)),
        dropped=(),
        gnl_dropped=(
            GnlDroppedTerm(None, 2, 1, 0.75, "no GNL thermal in the submarket"),
            GnlDroppedTerm(94, 1, None, 0.0, "no dated ring slot for thermal"),
        ),
    )

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts,
            mapping,
            _june_lag_2_plan(),
            summary=summarize_cut_families(cuts),
            names={},
        )

    deviation = next(
        d for d in sink if d.code == "boundary-fcf-gnl-anticipated-deviation"
    )
    assert "GNL terms of the cuts that reach no delivery window" in deviation.summary
    assert deviation.notes[1:] == [
        "Submarket 2, lag 1: no GNL thermal in the submarket, so its term "
        "(Σ pi_gnl 0.75) prices nothing in DECOMP either.",
        "Thermal 94, submarket 1: no dated ring slot for thermal.",
    ]


def test_emit_import_diagnostics_headline_excludes_near_zero_sum_group() -> None:
    """A group carrying a negligible share of the largest |Σ| stays in the
    table but out of the relative headline (deck magnitudes: Σ = -4412 with
    spread 392, against a Σ = -4e-05 group whose own ratio is 0.25)."""
    header = make_cortes_header(
        (), lag_maximo_gnl=1, n_patamares=3, submercado_codes=(1, 2)
    )
    # lag_maximo_gnl = 1: col(s, p, 1) = (s - 1) * 3 + (p - 1).
    pi_gnl = (-1340.0, -1340.0, -1732.0, -1e-05, -1e-05, -2e-05)
    record = make_cut_record(pi_varm=(), pi_gnl=pi_gnl, rhs=0.0)
    cuts = pack_boundary_cuts(header, (record,))
    plan = GnlRingPlan(
        targets=(GnlThermalTarget(94, 1), GnlThermalTarget(95, 2)),
        months={_MAY: GnlDeliveryMonth(1, (0.2, 0.3, 0.5))},
    )

    with dx.collect() as sink:
        _emit_import_diagnostics(
            cuts,
            _storage_only_mapping(),
            plan,
            summary=summarize_cut_families(cuts),
            names={},
        )

    deviation = next(
        d for d in sink if d.code == "boundary-fcf-gnl-anticipated-deviation"
    )
    assert deviation.table is not None
    rows_by_group = {(row[0], row[1]): row for row in deviation.table.rows}
    assert rows_by_group[(1, 1)][3] == pytest.approx(100 * 392.0 / 4412.0, abs=1e-2)
    assert rows_by_group[(2, 1)][3] == pytest.approx(25.0, abs=1e-2)
    assert f"is {392.0 / 4412.0:.1%} ({392.0:.4g} absolute)" in deviation.summary


# ---------------------------------------------------------------------------
# Coupling diagnostics.
# ---------------------------------------------------------------------------

_NAMES = {
    118: "BILLINGS",
    132: "LAJES",
    147: "FONTES AB",
    169: "SOBRADINHO",
    305: "ITIQUIRA II",
    901: "CUT PLANT",
}


def test_emit_coupling_diagnostics_is_silent_when_every_plant_owns_its_row() -> None:
    resolution = CouplingResolution((HydroCoupling(0, 0, 0.0),), (), ())

    with dx.collect() as sink:
        _emit_coupling_diagnostics(resolution, names=_NAMES)

    assert sink == []


def test_emit_coupling_diagnostics_reports_borrowed_owners() -> None:
    resolution = CouplingResolution(
        (HydroCoupling(0, 0, 0.0), HydroCoupling(1, 0)),
        (BorrowedOwner(147, 132, via_complex=True), BorrowedOwner(109, 118, False)),
        (),
    )

    with dx.collect() as sink:
        _emit_coupling_diagnostics(resolution, names=_NAMES)

    (owners,) = sink
    assert owners.code == "boundary-fcf-coefficient-owners"
    assert owners.severity is dx.Severity.INFO
    assert owners.table is not None
    assert owners.table.rows == [
        [147, "FONTES AB", 132, "LAJES", "complex (CX)"],
        [109, "", 118, "BILLINGS", "downstream"],
    ]


def test_emit_coupling_diagnostics_unowned_plant_is_an_error() -> None:
    resolution = CouplingResolution((), (), (305,))

    with dx.collect() as sink:
        _emit_coupling_diagnostics(resolution, names=_NAMES)

    (unowned,) = sink
    assert unowned.code == "boundary-fcf-unowned-plants"
    assert unowned.severity is dx.Severity.ERROR
    assert unowned.table is not None
    assert unowned.table.rows == [[305, "ITIQUIRA II"]]


def test_emit_transit_pricing_names_each_plant_and_its_price() -> None:
    mapping = MappingResult(
        cuts=pack_mapped_cuts(()),
        dropped=(),
        transit=(TransitPricing(156, by_storage=True), TransitPricing(169, False)),
    )
    id_map = make_id_map((156, 158, 169))

    with dx.collect() as sink:
        _emit_transit_pricing(mapping, id_map.hydro_code, names=_NAMES)

    (transit,) = sink
    assert transit.code == "boundary-fcf-transit-water-priced"
    assert transit.severity is dx.Severity.WARNING
    assert transit.table is not None
    assert transit.table.rows == [
        [156, "", "storage"],
        [169, "SOBRADINHO", "first inflow lag"],
    ]


def test_emit_transit_pricing_is_silent_without_transit_slots() -> None:
    with dx.collect() as sink:
        _emit_transit_pricing(
            MappingResult(cuts=pack_mapped_cuts(()), dropped=()),
            make_id_map((156,)).hydro_code,
            names={},
        )

    assert sink == []


def test_emit_unpriced_filling_storage_names_each_plant_and_its_representative_beta() -> (
    None
):
    resolution = CouplingResolution(
        (HydroCoupling(10, 0, 100.0), HydroCoupling(20, 1, None)),
        (),
        (),
        unpriced_fillings=(20,),
    )
    cuts = make_boundary_cuts(
        (10, 20),
        (
            make_cut_record(pi_varm=(0.4, 0.7)),
            make_cut_record(pi_varm=(9.0, 9.0), cut_id=2),
        ),
    )

    with dx.collect() as sink:
        _emit_unpriced_filling_storage(
            resolution,
            cuts,
            make_id_map((10, 20)).hydro_code,
            names={10: "PLANT 10", 20: "PLANT 20"},
        )

    (unpriced,) = sink
    assert unpriced.code == "boundary-fcf-filling-storage-unpriced"
    assert unpriced.severity is dx.Severity.WARNING
    assert unpriced.category == "Boundary FCF"
    assert unpriced.title == "Storage of filling plants not valued at the boundary (1)"
    assert unpriced.table is not None
    assert unpriced.table.rows == [[20, "PLANT 20", 0.7]]


def test_emit_unpriced_filling_storage_is_silent_without_an_unpriced_filling() -> None:
    resolution = CouplingResolution((HydroCoupling(10, 0, 100.0),), (), ())
    cuts = make_boundary_cuts((10,), (make_cut_record(pi_varm=(0.4,)),))

    with dx.collect() as sink:
        _emit_unpriced_filling_storage(
            resolution, cuts, make_id_map((10,)).hydro_code, names={}
        )

    assert sink == []


def test_emit_unpriced_filling_storage_gives_a_zero_beta_without_cut_records() -> None:
    resolution = CouplingResolution(
        (HydroCoupling(20, 0, None),), (), (), unpriced_fillings=(20,)
    )

    with dx.collect() as sink:
        _emit_unpriced_filling_storage(
            resolution,
            make_boundary_cuts((20,), ()),
            make_id_map((20,)).hydro_code,
            names={},
        )

    (unpriced,) = sink
    assert unpriced.table is not None
    assert unpriced.table.rows == [[20, "", 0.0]]


def test_priced_lag_months_keeps_only_depths_with_a_nonzero_coefficient() -> None:
    priced = _priced_lag_months(
        lag_months(2026, 4), (3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1)
    )

    assert priced == ((2026, 4), (2026, 2), (2025, 5))


def _import_with_unseeded_lag_months(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    months: tuple[tuple[int, int], ...],
) -> list[dx.Diagnostic]:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    case, _ = _stub_import_seams(
        monkeypatch, tmp_path, _boundary_stage_4_cuts(), graph_stage_id=4
    )
    monkeypatch.setattr(
        "novomodelo_bridge.decomp.fcf.importer._read_deck_coupling",
        lambda *_args: dataclasses.replace(_no_coupling(), unseeded_lag_months=months),
    )

    with dx.collect() as sink:
        import_boundary_fcf(
            case_dir,
            case,
            work_dir=tmp_path / "work",
            cost_scale_factor=1.0,
            config={},
        )

    return [
        diagnostic
        for diagnostic in sink
        if diagnostic.code == "boundary-fcf-inflow-lag-unseeded"
    ]


def test_import_boundary_fcf_reports_priced_lag_months_vazoes_does_not_carry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The observation tables of ``vazoes.rvN`` belong to the whole deck: a month
    is covered for every plant or for none, so the finding is per month and has
    no per-plant table."""
    (unseeded,) = _import_with_unseeded_lag_months(
        tmp_path, monkeypatch, ((2025, 6), (2025, 5))
    )

    assert unseeded.severity is dx.Severity.INFO
    assert unseeded.category == "Boundary FCF"
    assert unseeded.table is None
    assert unseeded.remediation is None
    assert "2 months" in unseeded.summary
    assert "2025-06, 2025-05" in unseeded.summary
    assert "reads them as zero" in unseeded.summary
    assert "does not make the results differ from DECOMP's" in unseeded.summary


def test_import_boundary_fcf_unseeded_lag_summary_agrees_with_one_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (unseeded,) = _import_with_unseeded_lag_months(tmp_path, monkeypatch, ((2025, 6),))

    assert "1 month" in unseeded.summary
    assert "reads it as zero" in unseeded.summary


def test_import_boundary_fcf_is_silent_when_vazoes_covers_every_priced_lag_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    case, _ = _stub_import_seams(
        monkeypatch, tmp_path, _boundary_stage_4_cuts(), graph_stage_id=4
    )

    with dx.collect() as sink:
        import_boundary_fcf(
            case_dir,
            case,
            work_dir=tmp_path / "work",
            cost_scale_factor=1.0,
            config={},
        )

    assert "boundary-fcf-inflow-lag-unseeded" not in {d.code for d in sink}
