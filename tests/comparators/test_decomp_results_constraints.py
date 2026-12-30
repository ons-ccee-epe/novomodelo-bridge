"""Constraints tab tests for ``comparators.decomp.results``.

Covers the register-term lookup helpers (stage-frame, storage, term
dispatch, RHE achieved LHS), the DECOMP-side generic-constraint LHS
derivation (``_generic_constraint_lhs_decomp``), and the Constraints tab's
``gc_*`` metadata in ``build_decomp_dataset``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from novomodelo_bridge.comparators.decomp.results import (
    _CONSTRAINT_NAME_RE,
    _GC_LHS_SCHEMA,
    _UNSUPPORTED_TERM_VARIABLES,
    _dec_oper_rhesoft_frame,
    _DecompConstraintLookups,
    _generic_constraint_lhs_decomp,
    _rhe_lhs_lookup,
    _stage_frame_to_lookup,
    _storage_lookup,
    _term_lookup_value,
    build_decomp_dataset,
)
from novomodelo_bridge.comparators.report_builder import build_comparison_report
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.units import MEAN_MONTH_HOURS
from novomodelo_bridge.decomp.constraint_registers import (
    ConstraintCensus,
    ConstraintRecord,
    ConstraintTerm,
)
from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.novomodelo.constraint_expr import ResolvedGenericConstraints
from tests.comparators.conftest import (
    _aligned_fixture,
    _extract_tab_content,
    _no_dec_oper,
    _patch_aligned_frames,
    _usih_frame,
    _write_generic_constraints_case,
)
from tests.conftest import _FakeDadger as _ConstraintFakeDadger
from tests.conftest import make_decomp_case


def _re_record(
    constraint_id: int,
    terms: tuple[ConstraintTerm, ...],
    *,
    stage_start: int = 0,
    stage_end: int = 1,
    family: str = "RE",
) -> ConstraintRecord:
    """A minimal `ConstraintRecord` fixture carrying only the fields
    `_generic_constraint_lhs_decomp` reads (`family`, `constraint_id`,
    `stage_start`/`stage_end`, `terms`); `bounds` is never read by the
    LHS derivation."""
    return ConstraintRecord(
        family=family,
        constraint_id=constraint_id,
        stage_start=stage_start,
        stage_end=stage_end,
        terms=terms,
        bounds={},
        per_block=family in ("RE", "HQ"),
    )


def _effective(
    code: int, volume_minimo: tuple[float, ...], volume_maximo: float = 500.0
) -> EffectiveCadastro:
    """Plant *code* with a per-stage ``volume_minimo``, one entry per stage."""
    base = pd.DataFrame(
        {code: {"volume_minimo": volume_minimo[0], "volume_maximo": volume_maximo}}
    ).T
    base.index.name = "codigo_usina"
    return EffectiveCadastro(
        base=base,
        n_stages=len(volume_minimo),
        stage_varying={(code, "volume_minimo"): volume_minimo},
    )


def _gc(cid: int, name: str, expression: str = "") -> dict[str, object]:
    """A minimal ``generic_constraints.json`` entry: only ``id``/``name``
    are read by `_generic_constraint_lhs_decomp` itself."""
    return {"id": cid, "name": name, "expression": expression}


class TestStageFrameToLookup:
    """`_stage_frame_to_lookup`: one `dec_oper_*` column -> {(code, stage):
    value}, 1-based `estagio` converted to 0-based `stage_id`."""

    def test_builds_zero_based_stage_lookup(self) -> None:
        frame = pl.DataFrame(
            {"codigo_usina": [10, 10], "estagio": [1, 2], "geracao_MW": [100.0, 90.0]}
        )
        assert _stage_frame_to_lookup(frame, "geracao_MW") == {
            (10, 0): 100.0,
            (10, 1): 90.0,
        }

    def test_empty_frame_returns_empty_dict(self) -> None:
        assert _stage_frame_to_lookup(pl.DataFrame(), "geracao_MW") == {}

    def test_missing_column_returns_empty_dict(self) -> None:
        frame = pl.DataFrame({"codigo_usina": [10], "estagio": [1]})
        assert _stage_frame_to_lookup(frame, "geracao_MW") == {}

    def test_null_values_are_skipped(self) -> None:
        frame = pl.DataFrame(
            {"codigo_usina": [10, 11], "estagio": [1, 1], "geracao_MW": [100.0, None]}
        )
        assert _stage_frame_to_lookup(frame, "geracao_MW") == {(10, 0): 100.0}


class TestStorageLookup:
    """`_storage_lookup`: absolute storage = useful volume + the stage's
    effective floor, the floor the conversion shifts an HV's bounds by."""

    def test_adds_each_stage_effective_floor(self) -> None:
        hydro_frame = pl.DataFrame(
            {
                "codigo_usina": [10, 10],
                "estagio": [1, 2],
                "volume_util_final_hm3": [120.0, 120.0],
            }
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(10,))
        assert _storage_lookup(hydro_frame, id_map, _effective(10, (30.0, 50.0))) == {
            (10, 0): 150.0,
            (10, 1): 170.0,
        }

    def test_unmapped_code_is_excluded(self) -> None:
        hydro_frame = pl.DataFrame(
            {"codigo_usina": [99], "estagio": [1], "volume_util_final_hm3": [120.0]}
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(10,))
        assert _storage_lookup(hydro_frame, id_map, _effective(10, (30.0,))) == {}


class TestTermLookupValue:
    """`_term_lookup_value`: dispatches one register term to its lookup."""

    def _lookups(self) -> _DecompConstraintLookups:
        return _DecompConstraintLookups(
            hydro_generation={(10, 0): 100.0},
            thermal_generation={(5, 0): 30.0},
            flow={"QDEF": {(10, 0): 80.0}},
            storage={(10, 0): 500.0},
        )

    def test_generation_term(self) -> None:
        term = ConstraintTerm(code=10, coefficient=1.0, variable="generation")
        assert _term_lookup_value(term, self._lookups(), 0) == 100.0

    def test_thermal_generation_term(self) -> None:
        term = ConstraintTerm(code=5, coefficient=1.0, variable="thermal_generation")
        assert _term_lookup_value(term, self._lookups(), 0) == 30.0

    def test_varm_term(self) -> None:
        term = ConstraintTerm(code=10, coefficient=1.0, variable="VARM")
        assert _term_lookup_value(term, self._lookups(), 0) == 500.0

    def test_flow_term(self) -> None:
        term = ConstraintTerm(code=10, coefficient=1.0, variable="QDEF")
        assert _term_lookup_value(term, self._lookups(), 0) == 80.0

    def test_unresolvable_stage_returns_none(self) -> None:
        term = ConstraintTerm(code=10, coefficient=1.0, variable="generation")
        assert _term_lookup_value(term, self._lookups(), 5) is None

    def test_unsupported_variable_returns_none(self) -> None:
        term = ConstraintTerm(code=0, coefficient=1.0, variable="interchange")
        assert _term_lookup_value(term, self._lookups(), 0) is None


class TestUnsupportedTermVariables:
    def test_contains_interchange_contract_and_qbom(self) -> None:
        assert _UNSUPPORTED_TERM_VARIABLES == frozenset(
            {"interchange", "contract", "QBOM"}
        )


class TestConstraintNameRe:
    """`_CONSTRAINT_NAME_RE`: recovers a novomodelo generic constraint's source
    family + register id from the emitter-authored ``name`` field."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("RE_401", ("RE", "401")),
            ("HQ_12", ("HQ", "12")),
            ("HV_5", ("HV", "5")),
            ("RHE_101", ("RHE", "101")),
        ],
    )
    def test_matches_known_prefixes(self, name: str, expected: tuple[str, str]) -> None:
        match = _CONSTRAINT_NAME_RE.match(name)
        assert match is not None
        assert match.groups() == expected

    @pytest.mark.parametrize("name", ["VminOP_1", "AGRINT_3", "RE401", ""])
    def test_rejects_unknown_names(self, name: str) -> None:
        assert _CONSTRAINT_NAME_RE.match(name) is None


class TestRheLhsLookup:
    """`_rhe_lhs_lookup`: RHE achieved LHS = valor_MW (the achieved value)."""

    def test_uses_valor_as_the_achieved_lhs(self) -> None:
        frame = pl.DataFrame(
            {
                "estagio": [4],
                "no": [4],
                "cenario": [1],
                "codigo_restricao": [101],
                "valor_MW": [34550.64],
                "violacao_absoluta_MW": [0.0],
            }
        )
        assert _rhe_lhs_lookup(frame) == {101: {3: 34550.64}}

    def test_uses_valor_not_the_bound_during_violation(self) -> None:
        # valor_MW is the achieved LHS; valor_MW + violacao_absoluta_MW would be
        # the target/bound (Meta), which must NOT be used as the LHS.
        frame = pl.DataFrame(
            {
                "estagio": [4],
                "no": [4],
                "cenario": [1],
                "codigo_restricao": [115],
                "valor_MW": [2951.58],
                "violacao_absoluta_MW": [145.83],
            }
        )
        lookup = _rhe_lhs_lookup(frame)
        assert lookup[115][3] == pytest.approx(2951.58)

    def test_empty_frame_returns_empty_dict(self) -> None:
        assert _rhe_lhs_lookup(pl.DataFrame()) == {}


class TestDecOperRhesoftFrame:
    """A deck without RHE constraints has no ``dec_oper_rhesoft.csv``; only a
    file that does not parse is a finding."""

    def test_an_absent_file_is_no_finding(self, tmp_path: Path) -> None:
        with dx.collect() as collected:
            frame = _dec_oper_rhesoft_frame(tmp_path)

        assert frame.is_empty()
        assert collected == []

    def test_an_unreadable_file_is_a_warning(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_rhesoft.csv").touch()

        with dx.collect() as collected:
            frame = _dec_oper_rhesoft_frame(tmp_path)

        assert frame.is_empty()
        [warning] = collected
        assert (warning.code, warning.severity, warning.summary) == (
            "report-file-unreadable",
            dx.Severity.WARNING,
            "dec_oper_rhesoft.csv could not be read, so the report leaves out "
            "DECOMP's side of the RHE constraints.",
        )


class TestGenericConstraintLhsDecomp:
    """`_generic_constraint_lhs_decomp`: the DECOMP-side LHS derivation.
    The census/id map now come from the shared `DecompCase`
    (`case.dadger`/`case.id_map`)
    instead of a per-call `_decomp_constraint_context` re-parse -- these
    tests build that `case` via `make_decomp_case` and patch the public
    `read_constraints` seam rather than the now-removed private helper."""

    def test_no_constraints_returns_empty_schema(self, tmp_path: Path) -> None:
        case = make_decomp_case(tmp_path)

        result = _generic_constraint_lhs_decomp(
            case, DecompIdMap(bus_codes=(), bus_names=()), []
        )

        assert result.schema == _GC_LHS_SCHEMA
        assert result.is_empty()

    def test_re_hydro_generation_terms_sum_by_coefficient(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        record = _re_record(
            401,
            (
                ConstraintTerm(code=155, coefficient=1.0, variable="generation"),
                ConstraintTerm(code=157, coefficient=1.0, variable="generation"),
            ),
        )
        census = ConstraintCensus(
            by_family={"RE": (record,), "HQ": (), "HV": (), "HE": ()}
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(155, 157))
        case = make_decomp_case(tmp_path, dadger=_ConstraintFakeDadger(), id_map=id_map)
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.constraint_registers.read_constraints",
            lambda *_a, **_k: census,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame(
                [
                    {"codigo_usina": 155, "estagio": 1, "geracao_MW": 3000.0},
                    {"codigo_usina": 157, "estagio": 1, "geracao_MW": 3077.78},
                ]
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(0, "RE_401")])

        row = result.row(0, named=True)
        assert row["constraint_id"] == 0
        assert row["stage_id"] == 0
        assert row["lhs_value"] == pytest.approx(6077.78)

    def test_late_joining_term_counts_only_from_its_stage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        record = _re_record(
            402,
            (
                ConstraintTerm(code=155, coefficient=1.0, variable="generation"),
                ConstraintTerm(
                    code=157,
                    coefficient=1.0,
                    variable="generation",
                    schedule=((1, 1.0),),
                ),
            ),
        )
        census = ConstraintCensus(
            by_family={"RE": (record,), "HQ": (), "HV": (), "HE": ()}
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(155, 157))
        case = make_decomp_case(tmp_path, dadger=_ConstraintFakeDadger(), id_map=id_map)
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.constraint_registers.read_constraints",
            lambda *_a, **_k: census,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame(
                [
                    {"codigo_usina": code, "estagio": stage, "geracao_MW": mw}
                    for code, mw in ((155, 300.0), (157, 100.0))
                    for stage in (1, 2)
                ]
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(0, "RE_402")])

        assert [r["lhs_value"] for r in result.to_dicts()] == [300.0, 400.0]

    def test_hv_varm_term_adds_each_stage_effective_floor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        record = _re_record(
            9001,
            (ConstraintTerm(code=10, coefficient=1.0, variable="VARM"),),
            family="HV",
            stage_start=0,
            stage_end=1,
        )
        census = ConstraintCensus(
            by_family={"RE": (), "HQ": (), "HV": (record,), "HE": ()}
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(10,))
        case = make_decomp_case(
            tmp_path,
            dadger=_ConstraintFakeDadger(),
            id_map=id_map,
            hidr=pd.DataFrame(),
            calendar=[],
        )
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.constraint_registers.read_constraints",
            lambda *_a, **_k: census,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame(
                [
                    {
                        "codigo_usina": 10,
                        "estagio": stage,
                        "volume_util_final_hm3": 120.0,
                    }
                    for stage in (1, 2)
                ]
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.converters.cadastro.build_effective_cadastro",
            lambda *_a, **_k: (_effective(10, (30.0, 50.0)), None),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(3, "HV_9001")])

        assert result.to_dicts() == [
            {"constraint_id": 3, "stage_id": 0, "lhs_value": 150.0},
            {"constraint_id": 3, "stage_id": 1, "lhs_value": 170.0},
        ]

    def test_rhe_soft_constraint_lhs_is_the_achieved_valor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A soft (RHE) constraint's per-stage ``lhs_value`` is the
        operation's achieved value (``valor_MW``) -- NOT valor + the shortfall
        (which would be the target/bound ``Meta``). Verified on a constructed
        fixture, independent of any census (RHE reads `DecOperRheSoft`
        directly); the shared case's ``dadger`` is a bare, register-less
        fake -- ``read_constraints`` degrades it to an empty census, which
        the RHE branch never consults."""
        case = make_decomp_case(
            tmp_path,
            dadger=_ConstraintFakeDadger(),
            id_map=DecompIdMap(bus_codes=(), bus_names=()),
        )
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
                    "estagio": [4],
                    "no": [4],
                    "cenario": [1],
                    "codigo_restricao": [115],
                    "limite_MW": [3097.40],
                    "valor_MW": [2951.58],
                    "violacao_absoluta_MW": [145.83],
                    "violacao_percentual": [1.412423],
                }
            ),
        )

        (tmp_path / "stages.json").write_text(
            '{"stages": [{"id": 3, "blocks": [{"id": 0, "hours": 168.0}]}]}',
            encoding="utf-8",
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(7, "RHE_115")])

        rows = result.to_dicts()
        assert len(rows) == 1
        assert rows[0]["constraint_id"] == 7
        assert rows[0]["stage_id"] == 3
        # valor_MW is MWmês: the mean month's hours, not the weekly stage's 168.
        assert rows[0]["lhs_value"] == pytest.approx(2951.58 * MEAN_MONTH_HOURS)

    def test_interchange_term_skips_whole_constraint_novomodelo_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An RE record mixing a resolvable ``generation`` term with an
        unresolvable ``interchange`` term must not fabricate a partial LHS
        from the resolvable term alone -- the whole constraint renders
        novomodelo-only."""
        record = _re_record(
            405,
            (
                ConstraintTerm(code=141, coefficient=1.0, variable="generation"),
                ConstraintTerm(
                    code=0,
                    coefficient=1.0,
                    variable="interchange",
                    submarket_de="SE",
                    submarket_para="S",
                ),
            ),
        )
        census = ConstraintCensus(
            by_family={"RE": (record,), "HQ": (), "HV": (), "HE": ()}
        )
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(141,))
        case = make_decomp_case(tmp_path, dadger=_ConstraintFakeDadger(), id_map=id_map)
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.constraint_registers.read_constraints",
            lambda *_a, **_k: census,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame(
                [{"codigo_usina": 141, "estagio": 1, "geracao_MW": 1000.0}]
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(2, "RE_405")])

        assert result.is_empty()

    def test_unrecognized_name_skips_constraint(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        case = make_decomp_case(
            tmp_path,
            dadger=_ConstraintFakeDadger(),
            id_map=DecompIdMap(bus_codes=(), bus_names=()),
        )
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
            lambda *_a, **_k: pl.DataFrame(),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(9, "VminOP_1")])

        assert result.is_empty()

    def test_empty_census_yields_no_re_hq_hv_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A shared case whose census carries no matching RE/HQ/HV record
        (a bare, register-less fake ``dadger`` -> ``read_constraints``
        degrades to an empty census) must degrade RE/HQ/HV to novomodelo-only,
        never raise, even when the matching ``dec_oper_usih`` generation
        value is otherwise available."""
        case = make_decomp_case(
            tmp_path,
            dadger=_ConstraintFakeDadger(),
            id_map=DecompIdMap(bus_codes=(), bus_names=()),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usih",
            lambda *_a, **_k: _usih_frame(
                [{"codigo_usina": 155, "estagio": 1, "geracao_MW": 3000.0}]
            ),
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_usit",
            _no_dec_oper,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.read_dec_oper_rhesoft",
            lambda *_a, **_k: pl.DataFrame(),
        )

        result = _generic_constraint_lhs_decomp(case, case.id_map, [_gc(0, "RE_401")])

        assert result.is_empty()


class TestBuildDecompDatasetConstraints:
    """Fills ``gc_constraints``/``gc_bounds``/``gc_lhs_reference``/
    ``gc_lhs_novomodelo`` -- the novomodelo-side pieces reused verbatim from
    `constraints`, the DECOMP-side LHS newly derived."""

    def test_no_generic_constraints_case_renders_empty_no_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_fixture())
        case_dir = tmp_path / "case"
        output_dir = _write_generic_constraints_case(case_dir, [], [])

        dataset = build_decomp_dataset(case_dir, output_dir)

        assert dataset.render.gc_constraints == []
        assert dataset.render.gc_lhs_reference.is_empty()
        assert dataset.render.gc_lhs_novomodelo.is_empty()
        html = build_comparison_report(dataset)  # must not raise
        constraints_tab = _extract_tab_content(html, "tab-constraints")
        assert "Generic Constraints — LHS vs Bound" in constraints_tab

    def test_populated_case_wires_gc_metadata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _patch_aligned_frames(monkeypatch, _aligned_fixture())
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

        assert dataset.render.gc_constraints == constraints
        assert dataset.render.gc_bounds.height == 1
        nw_row = dataset.render.gc_lhs_reference.row(0, named=True)
        assert nw_row["constraint_id"] == 0
        assert nw_row["stage_id"] == 0
        assert nw_row["lhs_value"] == pytest.approx(2951.58 * MEAN_MONTH_HOURS)
        cb_row = dataset.render.gc_lhs_novomodelo.row(0, named=True)
        assert cb_row == {"constraint_id": 0, "stage_id": 0, "lhs_value": 3000.0}

        html = build_comparison_report(dataset)
        constraints_tab = _extract_tab_content(html, "tab-constraints")
        assert "Generic Constraints — LHS vs Bound" in constraints_tab
        assert "Plotly.newPlot" in constraints_tab

    def test_rhe_lhs_uses_the_resolved_view_and_bound_stays_raw_nonnegative(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Regression guard: the RHE novomodelo-side LHS is evaluated from the
        resolved view (novomodelo's own coefficients) -- and, unlike the VminOP
        useful-volume path, the RHE absolute-storage bound is NEVER
        useful-energy-shifted (dead volume can exceed the bound for DECOMP
        RHE), so it must reach the dataset unchanged and non-negative.
        """
        _patch_aligned_frames(monkeypatch, _aligned_fixture())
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
        raw_bound_lower = 3097.40
        bound_rows = [
            {
                "constraint_id": 0,
                "stage_id": 0,
                "block_id": None,
                "bound_lower": raw_bound_lower,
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
        calls: list[tuple[ResolvedGenericConstraints, Path]] = []

        def _capturing_evaluate_lhs_novomodelo(
            resolved: ResolvedGenericConstraints, novomodelo_output_dir: Path
        ) -> pl.DataFrame:
            calls.append((resolved, novomodelo_output_dir))
            return pl.DataFrame(
                {"constraint_id": [0], "stage_id": [0], "lhs_value": [3000.0]}
            )

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.constraints.evaluate_lhs_novomodelo",
            _capturing_evaluate_lhs_novomodelo,
        )

        dataset = build_decomp_dataset(case_dir, output_dir)

        # evaluate_lhs_novomodelo received the resolved view and the output dir.
        assert len(calls) == 1
        assert [c["name"] for c in calls[0][0].constraints] == ["RHE_115"]
        assert calls[0][1] == output_dir

        bound_row = dataset.render.gc_bounds.row(0, named=True)
        assert bound_row["bound_lower"] == pytest.approx(raw_bound_lower)
        assert bound_row["bound_lower"] >= 0.0
