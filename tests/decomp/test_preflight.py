"""Tests for ``check decomp`` — deck validation without conversion."""

from __future__ import annotations

import inspect
import json
import shutil
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from idecomp.decomp.hidr import Hidr
from idecomp.decomp.modelos.dadger import (
    ACALTEFE,
    ACCOTVAZ,
    ACNCHAVE,
    ACNPOSNW,
    ACTIPERH,
    ACVERTJU,
    ACVOLMIN,
)

from novomodelo_bridge.core.coupling_auxiliary import coupling_auxiliary_id
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, collect
from novomodelo_bridge.core.errors import (
    BridgeError,
    FieldParseError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)
from novomodelo_bridge.core.libs_index import UNREAD_LINES_CODE
from novomodelo_bridge.core.preflight import (
    CheckItem,
    PreflightResult,
    PreflightVerdict,
    optional_input_advisory,
)
from novomodelo_bridge.decomp.case import DecompCase
from novomodelo_bridge.decomp.constraint_registers import (
    detect_unconverted_rha,
    drop_unknown_entities,
    read_constraints,
)
from novomodelo_bridge.decomp.converters.anticipated import (
    fill_undeclared_block_hours,
    gnl_block_commitments,
    read_gnl_model,
)
from novomodelo_bridge.decomp.converters.cadastro import (
    _SCALAR_AC_SPECS,
    ALL_AC_CLASSES,
    APPLIED_AC_CLASSES,
    DEFERRED_AC_CLASSES,
    CadastroResolutionReport,
    EffectiveCadastro,
    OutOfHorizon,
    ac_overrides_deferred_diagnostic,
    topology_varies_diagnostic,
)
from novomodelo_bridge.decomp.files import DecompFiles
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.pipeline import (
    _read_constraint_census,
    convert_decomp_case,
)
from novomodelo_bridge.decomp.preflight import (
    _ac_coverage,
    _gnl_generation_read,
    _load_factor_check,
    _special_constraint_coverage,
    _SpecialConstraintRegisters,
    run_decomp_preflight,
)
from tests._fcf_fixtures import make_cortes_header
from tests.conftest import (
    branching_vazoes,
    make_decomp_case,
    write_dated_cotvol_findings_copy,
    write_filling_overlay,
)
from tests.decomp.conftest import (
    StubRestricoes,
    re_formula,
    re_inequacao_per_pat,
)
from tests.decomp.test_cadastro import _FakeDadger
from tests.decomp.test_constraint_registers import (
    _cm,
    _coeff,
    _decl,
    _ft,
    _he,
    _lu,
    _lv,
    _qdef_ceiling_and_floor,
)
from tests.decomp.test_constraint_registers import _FakeDadger as _ConstraintFakeDadger
from tests.decomp.test_network_load import (
    _ID_MAP,
    _calendar_rv3,
    _dp_frame,
    _StubDadger,
)


class TestDiscoveryFailure:
    def test_a_directory_that_is_not_a_deck_blocks(self, tmp_path: Path) -> None:
        result = run_decomp_preflight(tmp_path)
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert result.checks[0].passed is False
        assert result.diagnostics, "a blocking verdict must carry a diagnostic"

    def test_nothing_is_written(self, tmp_path: Path) -> None:
        run_decomp_preflight(tmp_path)
        assert list(tmp_path.iterdir()) == []


def _decomp_files(tmp_path: Path) -> DecompFiles:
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


class TestIdMapReconcile:
    """A typed refusal from ``from_dadger`` (a parse failure or an SB record the
    case cannot carry) and the id map's own invariant checks all degrade to a
    diagnosed ``WILL_NOT_CONVERT`` instead of crashing.
    """

    def _run_with_id_map_error(self, tmp_path: Path, error: Exception):
        files = _decomp_files(tmp_path)
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "novomodelo_bridge.decomp.preflight.discover_decomp_files",
                    return_value=files,
                )
            )
            stack.enter_context(
                patch(
                    "idecomp.decomp.Dadger.read",
                    return_value=object(),
                )
            )
            stack.enter_context(
                patch(
                    "novomodelo_bridge.decomp.id_map.DecompIdMap.from_dadger",
                    side_effect=error,
                )
            )
            return run_decomp_preflight(tmp_path)

    def test_field_parse_error_reconciles_to_will_not_convert(
        self, tmp_path: Path
    ) -> None:
        error = FieldParseError(
            "the deck has no SB records; cannot build the id map",
            field="SB register",
        )
        result = self._run_with_id_map_error(tmp_path, error)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        id_map_check = next(c for c in result.checks if c.label == "Entity id map")
        assert id_map_check.passed is False
        assert any(d.code == "source-field-parse" for d in result.diagnostics)

    def test_unsupported_source_error_reconciles_to_will_not_convert(
        self, tmp_path: Path
    ) -> None:
        error = UnsupportedSourceError(
            "dadger.rvN declares a subsystem named IV in SB.",
            path="dadger.rvN",
            field="SB nome_submercado",
        )
        result = self._run_with_id_map_error(tmp_path, error)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        id_map_check = next(c for c in result.checks if c.label == "Entity id map")
        assert id_map_check.passed is False
        diagnostic = next(
            d for d in result.diagnostics if d.code == "source-unsupported"
        )
        assert list(diagnostic.notes) == [
            "file: dadger.rvN",
            "field: SB nome_submercado",
        ]

    def test_post_init_value_error_is_still_caught(self, tmp_path: Path) -> None:
        error = ValueError("bus codes must be strictly ascending; got (2, 1)")
        result = self._run_with_id_map_error(tmp_path, error)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        id_map_check = next(c for c in result.checks if c.label == "Entity id map")
        assert id_map_check.passed is False


class TestDiversionTermCheck:
    def test_a_qdes_term_on_a_plant_without_a_diversion_fails_as_convert_refuses_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        """An HQ restriction on the diverted flow of plant 1, which has no
        ``desvio`` in ``hidr.dat`` and no ``AC DESVIO`` record."""
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        anchor = "UH    1  10        96.13               1\n"
        limits = (" " * 10 + f"{50.0:>10.2f}") * 3
        records = (
            "HQ  901   1    1\n"
            f"LQ  901   1   {limits}\n"
            f"CQ  901   1     1  {1.0:>10.7f}     QDES\n"
        )
        text = dadger.read_text(encoding="latin-1")
        assert text.count(anchor) == 1
        dadger.write_text(text.replace(anchor, anchor + records), encoding="latin-1")

        with pytest.raises(FieldParseError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "HQ 901"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        coverage = next(
            c for c in result.checks if c.label == "Special-constraint coverage"
        )
        assert coverage.passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert diagnostic.summary == str(raised.value)


_DEFICIT_LABEL = "CD deficit curves are convertible"
_SUBSYSTEM_1_CD = (
    b"CD   2    1   2PDEF      1     100   8291.25  100   8291.25  100   8291.25"
)


def _deficit_check_of(result: PreflightResult) -> CheckItem:
    return next(c for c in result.checks if c.label == _DEFICIT_LABEL)


class TestDeficitCheck:
    def test_the_mini_deck_prices_its_four_subsystems(
        self, decomp_mini_deck: Path
    ) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        deficit = _deficit_check_of(result)
        assert (deficit.passed, deficit.detail) == (True, "4 subsystems priced")

    def test_a_zero_cost_fails_as_convert_decomp_refuses_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            decomp_mini_deck,
            tmp_path,
            _SUBSYSTEM_1_CD,
            _SUBSYSTEM_1_CD.replace(b"  100   8291.25", b"  100      0.00"),
        )

        with pytest.raises(FieldParseError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "CD custo"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _deficit_check_of(result).passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert diagnostic.summary == str(raised.value)

    def test_limits_below_the_whole_load_fail_as_convert_decomp_refuses_them(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            decomp_mini_deck,
            tmp_path,
            _SUBSYSTEM_1_CD,
            _SUBSYSTEM_1_CD.replace(b"  100   8291.25", b"   50   8291.25"),
        )

        with pytest.raises(UnsupportedSourceError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "CD limite_superior"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _deficit_check_of(result).passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-unsupported"]
        assert diagnostic.summary == str(raised.value)

    def test_a_deck_without_cd_curves_fails_as_convert_decomp_refuses_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        lines = dadger.read_bytes().splitlines(keepends=True)
        kept = [line for line in lines if not line.startswith(b"CD ")]
        assert len(lines) - len(kept) == 8
        dadger.write_bytes(b"".join(kept))

        with pytest.raises(UnsupportedSourceError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "CD codigo_submercado"
        assert "subsystem 1" in str(raised.value)
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _deficit_check_of(result).passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-unsupported"]
        assert diagnostic.summary == str(raised.value)

    def test_a_malformed_calendar_skips_the_deficit_check(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        lines = dadger.read_bytes().splitlines(keepends=True)
        kept = [line for line in lines if not line.startswith(b"DP")]
        assert len(kept) < len(lines)
        dadger.write_bytes(b"".join(kept))
        result = run_decomp_preflight(deck)

        labels = [c.label for c in result.checks]
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _DEFICIT_LABEL not in labels


_FILLING_LABEL = "Dead-volume filling"
_OVERLAY_VM = b"VM    1    60.  60."


def _filling_check_of(result: PreflightResult) -> CheckItem:
    return next(c for c in result.checks if c.label == _FILLING_LABEL)


class TestDeadVolumeFillingCheck:
    def test_a_short_filling_fails_as_convert_decomp_refuses_it(
        self, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            write_filling_overlay(tmp_path / "overlay"),
            tmp_path,
            _OVERLAY_VM,
            b"VM    1    10.  10.",
        )

        with pytest.raises(UnsupportedSourceError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "VM"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _filling_check_of(result).passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-unsupported"]
        assert diagnostic.summary == str(raised.value)
        assert not (tmp_path / "out").exists()

    def test_a_filling_that_reaches_its_minimum_passes_with_its_plant_count(
        self, tmp_path: Path
    ) -> None:
        result = run_decomp_preflight(write_filling_overlay(tmp_path / "overlay"))

        filling = _filling_check_of(result)
        assert (filling.passed, filling.detail) == (
            True,
            "1 plant filled by the entry",
        )
        assert result.verdict is not PreflightVerdict.WILL_NOT_CONVERT

    def test_a_duplicate_vm_record_fails_as_convert_decomp_refuses_it(
        self, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            write_filling_overlay(tmp_path / "overlay"),
            tmp_path,
            _OVERLAY_VM,
            _OVERLAY_VM,
            b"VM    1    30.",
        )

        with pytest.raises(FieldParseError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert raised.value.field == "VM codigo_usina"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert _filling_check_of(result).passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert diagnostic.summary == str(raised.value)

    def test_a_deck_without_a_filling_plant_has_no_item(
        self, decomp_mini_deck: Path
    ) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        assert _FILLING_LABEL not in [c.label for c in result.checks]


class TestTreeShapeCheck:
    def test_a_trunk_that_branches_fails_as_convert_decomp_refuses_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        with branching_vazoes():
            with pytest.raises(UnsupportedSourceError) as raised:
                convert_decomp_case(decomp_mini_deck, tmp_path / "out")
            result = run_decomp_preflight(decomp_mini_deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        shape = next(c for c in result.checks if c.label.startswith("Tree shape"))
        assert shape.passed is False
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-unsupported"]
        assert diagnostic.summary == str(raised.value)
        assert list(diagnostic.notes) == [
            "file: vazoes.rvN",
            "field: probabilidades cenario",
        ]

    def test_a_terminal_fan_passes_with_its_width(self, decomp_mini_deck: Path) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        shape = next(c for c in result.checks if c.label.startswith("Tree shape"))
        assert (shape.passed, shape.detail) == (True, "a terminal fan of 2 scenarios")


_TAILRACE_LABEL = "VL/VU/VA tailrace lateral-flow records"
_VA_BELO_MONTE = b"VA   288   288             0.07"


def _deck_with_dadger_record(
    deck: Path, tmp_path: Path, record: bytes, *lines: bytes
) -> Path:
    """A copy of *deck* whose dadger line *record* becomes *lines*, written with
    the deck's own line ending (CRLF in a Windows checkout)."""
    copy = tmp_path / "deck"
    shutil.copytree(deck, copy)
    dadger = copy / "dadger.rv2"
    text = dadger.read_bytes()
    eol = b"\r\n" if b"\r\n" in text else b"\n"
    assert text.count(record + eol) == 1
    dadger.write_bytes(
        text.replace(record + eol, b"".join(line + eol for line in lines))
    )
    return copy


def _tailrace_findings(diagnostics: list[Diagnostic]) -> list[dict[str, object]]:
    return [d.to_dict() for d in diagnostics if d.code.startswith("tailrace-")]


class TestTailraceRecords:
    def test_mini_deck_reports_its_records(self, decomp_mini_deck: Path) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        [item] = [c for c in result.checks if c.label == _TAILRACE_LABEL]
        assert item.passed is True
        assert item.detail == (
            "4 VL, 4 VU, 1 VA records; 4 plants declare a lateral flow"
        )
        assert not [d for d in result.diagnostics if d.code.startswith("tailrace-")]

    def test_findings_match_what_convert_decomp_reports(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            decomp_mini_deck,
            tmp_path,
            _VA_BELO_MONTE,
            _VA_BELO_MONTE,
            b"VA   288   288             0.10",
            b"VU   288   288             0.50",
        )

        report = convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        findings = _tailrace_findings(result.diagnostics)
        assert findings == _tailrace_findings(report.diagnostics)
        by_code = {d["code"]: d["severity"] for d in findings}
        assert by_code["tailrace-duplicate-influence-summed"] == "info"
        assert by_code["tailrace-self-outflow-folded"] == "info"
        [item] = [c for c in result.checks if c.label == _TAILRACE_LABEL]
        assert item.detail == (
            "4 VL, 5 VU, 2 VA records; 4 plants declare a lateral flow"
        )

    def test_a_dormant_plant_has_no_gauge_and_influences_no_outflow(
        self, decomp_mini_deck: Path, decomp_mini_case: DecompCase, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            decomp_mini_deck,
            tmp_path,
            _VA_BELO_MONTE,
            _VA_BELO_MONTE,
            b"VA   288   260             0.20",
            b"VU   288   260             0.50",
        )

        report = convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        findings = _tailrace_findings(result.diagnostics)
        assert findings == _tailrace_findings(report.diagnostics)
        assert [finding["code"] for finding in findings] == [
            "tailrace-gauge-not-in-case"
        ]
        id_map = decomp_mini_case.id_map
        hydros = json.loads(
            (tmp_path / "out" / "system" / "hydros.json").read_text("utf-8")
        )["hydros"]
        flow = next(h for h in hydros if h["id"] == id_map.hydro_id(288))[
            "tailrace_flow"
        ]
        belo_monte_only = [id_map.hydro_id(314)]
        assert [i["hydro_id"] for i in flow["outflow_influences"]] == belo_monte_only
        assert [
            i["hydro_id"] for i in flow["incremental_inflow_influences"]
        ] == belo_monte_only

    def test_a_negative_factor_fails_the_check_as_convert_decomp_refuses_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_dadger_record(
            decomp_mini_deck,
            tmp_path,
            _VA_BELO_MONTE,
            b"VA   288   288            -0.07",
        )

        with pytest.raises(FieldParseError) as raised:
            convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [item] = [c for c in result.checks if c.label == _TAILRACE_LABEL]
        assert (item.passed, item.detail) == (False, str(raised.value))
        assert [
            d.summary for d in result.diagnostics if d.severity is Severity.ERROR
        ] == [str(raised.value)]


_CANAL_CODE = "hydro-canal-plant-outflow-floor"
_MISSING_CUT_FILES_CODE = "boundary-fcf-cut-files-missing"
_CANAL_LABEL = "Canal-plant outflow floors"
_AC_DESVIO_118 = b"AC  118  DESVIO      119    100.00"
_AC_DESVIO_115 = b"AC  115  DESVIO      114    100.00"
_CANAL_FLOOR_FINDER = (
    "novomodelo_bridge.decomp.converters.bounds.canal_plant_floor_finding"
)


def _canal_rows(diagnostics: list[Diagnostic]) -> list[list[object]]:
    [finding] = [d for d in diagnostics if d.code == _CANAL_CODE]
    assert finding.table is not None
    return [list(row) for row in finding.table.rows]


def _deck_with_a_canal_plant(decomp_mini_deck: Path, tmp_path: Path) -> Path:
    """The mini deck with an ``AC DESVIO`` from plant 115, whose ``RQ`` floor is
    5 m³/s, to plant 114."""
    return _deck_with_dadger_record(
        decomp_mini_deck, tmp_path, _AC_DESVIO_118, _AC_DESVIO_118, _AC_DESVIO_115
    )


class TestCanalPlantFloors:
    def test_an_ac_desvio_plant_with_a_minimum_outflow_warns(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_a_canal_plant(decomp_mini_deck, tmp_path)

        result = run_decomp_preflight(deck)

        rows = _canal_rows(result.diagnostics)
        assert [115, "G.P. SOUZA", 114, "D. FRANCISCA", 5.0, "RQ"] in rows
        baseline = _canal_rows(run_decomp_preflight(decomp_mini_deck).diagnostics)
        assert {row[0] for row in rows} - {row[0] for row in baseline} == {115}
        assert result.verdict is PreflightVerdict.WARNINGS
        assert all(check.passed for check in result.checks)
        assert "decomp-runofriver-outflow-relaxed" not in {
            d.code for d in result.diagnostics
        }

    def test_convert_decomp_reports_the_rows_check_decomp_does(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_a_canal_plant(decomp_mini_deck, tmp_path)

        report = convert_decomp_case(deck, tmp_path / "out", dry_run=True)

        assert _canal_rows(report.diagnostics) == _canal_rows(
            run_decomp_preflight(deck).diagnostics
        )

    def test_a_floor_that_cannot_be_read_fails_the_item(
        self, decomp_mini_deck: Path
    ) -> None:
        refusal = FieldParseError(
            "the RQ record gives no minimum outflow", path="dadger.rv2", field="RQ"
        )

        with patch(_CANAL_FLOOR_FINDER, side_effect=refusal):
            result = run_decomp_preflight(decomp_mini_deck)

        [item] = [c for c in result.checks if c.label == _CANAL_LABEL]
        assert (item.passed, item.detail) == (False, str(refusal))
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert diagnostic.summary == str(refusal)


_STAGE_LEVEL_CODES = (
    "decomp-ac-level-out-of-order",
    "decomp-ac-cotvol-not-followed",
    "decomp-ac-cotvol-fixed-level",
    "decomp-ac-cotvol-held-levels",
    "decomp-ac-curve-extended",
    "decomp-spill-sill-not-modeled",
)
_STAGE_VOLUMES_LABEL = "AC level stage volumes resolvable"
_STAGE_VOLUMES_RESOLVER = (
    "novomodelo_bridge.decomp.converters.cadastro.findings.plant_stage_volumes"
)


def _dated_cotvol_findings(diagnostics: list[Diagnostic]) -> list[dict[str, object]]:
    return [d.to_dict() for d in diagnostics if d.code in _STAGE_LEVEL_CODES]


#: JIRAU's ``COTVOL`` level (m) by ``AC`` date: stage 1 asks 320 m of a
#: ``hidr.dat`` polynomial that peaks at 306.25 m.
_UNREACHABLE_COTVOL_LEVELS = {
    "MAR  1 2026": "306.00",
    "MAR  2 2026": "320.00",
    "MAR  3 2026": "306.00",
    "ABR  1 2026": "306.00",
}


#: JIRAU's (285) volume-cota polynomial ``300 + 0.02·V − 1.6e-5·V²`` (m, V in
#: hm³), peaking at 625 hm³.
_PEAKED_VC = (300.0, 0.02, -1.6e-5, 0.0, 0.0)


def _copy_with_peaked_jirau(src: Path, dst: Path, **cadastro: object) -> list[str]:
    """The ``dadger.rv2`` lines of the mini deck at *src* copied to *dst*,
    JIRAU (285) given the ``hidr.dat`` polynomial :data:`_PEAKED_VC` over
    [400, 600] hm³ and the *cadastro* columns."""
    shutil.copytree(src, dst)
    hidr = Hidr.read(str(dst / "hidr.dat"))
    frame = hidr.cadastro
    for column, value in {
        "volume_minimo": 400.0,
        "volume_maximo": 600.0,
        "volume_referencia": 500.0,
        **{f"a{i}_volume_cota": c for i, c in enumerate(_PEAKED_VC)},
        **cadastro,
    }.items():
        frame.loc[285, column] = value
    hidr.cadastro = frame
    hidr.write(str(dst / "hidr.dat"))
    return (dst / "dadger.rv2").read_text(encoding="latin-1").splitlines(keepends=True)


def _jirau_cotvol_index(lines: list[str], ordem: int, month: str) -> int:
    (index,) = [
        i
        for i, line in enumerate(lines)
        if line.startswith(f"AC  285  COTVOL        {ordem}")
        and line.rstrip().endswith(month)
    ]
    return index


def _write_unreachable_cotvol_copy(src: Path, dst: Path) -> Path:
    """The mini deck at *src* copied to *dst*, JIRAU (285) given
    :data:`_PEAKED_VC` and :data:`_UNREACHABLE_COTVOL_LEVELS`."""
    lines = _copy_with_peaked_jirau(src, dst)
    for month, level in _UNREACHABLE_COTVOL_LEVELS.items():
        index = _jirau_cotvol_index(lines, 1, month)
        lines[index] = lines[index].replace(" 90.00", level)
    (dst / "dadger.rv2").write_text("".join(lines), encoding="latin-1")
    return dst


def _write_falling_level_copy(src: Path, dst: Path) -> Path:
    """The mini deck at *src* copied to *dst*, JIRAU (285) a ``M`` plant on
    :data:`_PEAKED_VC` held at ``AC VOLMIN = VOLMAX`` 700 hm³ on stages 1-2,
    past the polynomial's peak, with no ``COTVOL`` there: its ``MAR 2`` and
    ``MAR 3`` rows restate the base polynomial, its ``MAR 1`` and ``ABR 1``
    rows ask 306.00 m (500 hm³), and ``ABR 1`` restores [400, 600] hm³."""
    lines = _copy_with_peaked_jirau(src, dst, tipo_regulacao="M")
    for month in ("MAR  1 2026", "ABR  1 2026"):
        index = _jirau_cotvol_index(lines, 1, month)
        lines[index] = lines[index].replace(" 90.00", "306.00")
    for month in ("MAR  2 2026", "MAR  3 2026"):
        for ordem, coefficient in enumerate(_PEAKED_VC, start=1):
            index = _jirau_cotvol_index(lines, ordem, month)
            line = lines[index]
            # ACCOTVOL's coefficient is the 15-column field from column 24.
            lines[index] = f"{line[:24]}{coefficient:15.6f}{line[39:]}"
    anchor = _jirau_cotvol_index(lines, 5, "ABR  1 2026")
    eol = "\r\n" if lines[anchor].endswith("\r\n") else "\n"
    lines[anchor + 1 : anchor + 1] = [
        f"AC  285  {register}{volume:>14.2f}{'':40}{month}{eol}"
        for month, volmin, volmax in (
            ("MAR  2 2026", 700.0, 700.0),
            ("ABR  1 2026", 400.0, 600.0),
        )
        for register, volume in (("VOLMIN", volmin), ("VOLMAX", volmax))
    ]
    (dst / "dadger.rv2").write_text("".join(lines), encoding="latin-1")
    return dst


class TestStageLevelFindings:
    def test_findings_match_what_convert_decomp_reports(self, tmp_path: Path) -> None:
        deck = write_dated_cotvol_findings_copy(tmp_path / "deck")

        report = convert_decomp_case(deck, tmp_path / "out")
        result = run_decomp_preflight(deck)

        findings = _dated_cotvol_findings(result.diagnostics)
        assert findings == _dated_cotvol_findings(report.diagnostics)
        assert [finding["code"] for finding in findings] == list(_STAGE_LEVEL_CODES)

    def test_the_findings_warn_without_a_check_item(self, tmp_path: Path) -> None:
        deck = write_dated_cotvol_findings_copy(tmp_path / "deck")

        result = run_decomp_preflight(deck)

        assert result.verdict is PreflightVerdict.WARNINGS
        assert all(check.passed for check in result.checks)
        assert _STAGE_VOLUMES_LABEL not in {check.label for check in result.checks}

    def test_a_stage_volume_that_cannot_be_resolved_fails_the_item(
        self, decomp_mini_deck: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refusal = ValueError("plant 285, stage 3: boom")
        monkeypatch.setattr(_STAGE_VOLUMES_RESOLVER, MagicMock(side_effect=refusal))

        result = run_decomp_preflight(decomp_mini_deck)

        [item] = [c for c in result.checks if c.label == _STAGE_VOLUMES_LABEL]
        assert (item.passed, item.detail) == (False, "plant 285, stage 3: boom")
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert [
            d.summary for d in result.diagnostics if d.severity is Severity.ERROR
        ] == ["plant 285, stage 3: boom"]

    def test_an_unreachable_cotvol_fails_the_stage_volume_check(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _write_unreachable_cotvol_copy(decomp_mini_deck, tmp_path / "deck")

        result = run_decomp_preflight(deck)

        [item] = [c for c in result.checks if c.label == _STAGE_VOLUMES_LABEL]
        assert item.passed is False
        assert item.detail is not None
        assert item.detail.startswith(
            "hidr.dat: the volume-cota polynomial of plant 285 (JIRAU)"
        )
        assert "AC COTVOL level 320.0 m of stage 1;" in item.detail
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [error] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert error.summary == item.detail

    def test_a_non_monotonic_extension_fails_the_stage_volume_check(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _write_falling_level_copy(decomp_mini_deck, tmp_path / "deck")

        result = run_decomp_preflight(deck)

        [item] = [c for c in result.checks if c.label == _STAGE_VOLUMES_LABEL]
        assert item.passed is False
        assert item.detail is not None
        assert item.detail.startswith(
            "hidr.dat: the volume-cota polynomial of plant 285 (JIRAU) stops rising"
        )
        assert item.detail.endswith(
            "above its maximum volume; the AC VOLMIN/VOLMAX level of stages 1-2 "
            "lies beyond it."
        )
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [error] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert error.summary == item.detail


class TestTabCharacterAdvisory:
    def test_tab_in_a_register_line_warns_and_one_in_a_comment_does_not(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        lines = dadger.read_bytes().split(b"\n")
        assert lines[0].startswith(b"&") and lines[6].startswith(b"TE")
        lines[0] = b"&\t" + lines[0][1:]
        lines[6] = lines[6].rstrip(b"\r") + b"\t"
        dadger.write_bytes(b"\n".join(lines))

        result = run_decomp_preflight(deck)

        tab = [d for d in result.diagnostics if d.code == "source-tab-character"]
        assert len(tab) == 1 and tab[0].severity is Severity.WARNING
        assert tab[0].table is not None
        assert tab[0].table.rows == [["dadger.rv2", "7"]]
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_mini_deck_has_no_tab_warning(self, decomp_mini_deck: Path) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        assert "source-tab-character" not in {d.code for d in result.diagnostics}
        assert any(
            check.detail == "none found" and check.passed for check in result.checks
        )


class TestEmptyHydroRegistry:
    def test_an_empty_hidr_fails_the_cadastro_check(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        (deck / "hidr.dat").write_bytes(b"")

        with pytest.warns(UserWarning):
            result = run_decomp_preflight(deck)

        [check] = [
            c for c in result.checks if c.label == "AC cadastro overrides resolvable"
        ]
        assert check.passed is False
        assert check.detail is not None
        assert check.detail.startswith("hidr.dat holds no hydro plant records")
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT


_CUT_FILES_LABEL = "Boundary FCF cut files"


def _cut_files_check(result: PreflightResult) -> CheckItem:
    [check] = [c for c in result.checks if c.label == _CUT_FILES_LABEL]
    return check


class TestCutFilesCheck:
    def test_cut_files_the_fc_records_name_but_the_deck_lacks_warn(
        self, decomp_mini_deck: Path
    ) -> None:
        result = run_decomp_preflight(decomp_mini_deck)

        check = _cut_files_check(result)
        assert (check.passed, check.detail) == (True, "not found; see the warning")
        assert _MISSING_CUT_FILES_CODE in {
            d.code for d in result.diagnostics if d.severity is Severity.WARNING
        }
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_cut_files_found_pass_without_a_warning(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)

        with patch(
            "novomodelo_bridge.decomp.fcf.coupling.read_cortesh",
            return_value=make_cortes_header((260,)),
        ):
            result = run_decomp_preflight(deck)

        assert _cut_files_check(result).detail == "found"
        assert _MISSING_CUT_FILES_CODE not in {d.code for d in result.diagnostics}

    def test_a_deck_without_fc_records_declares_none(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        lines = dadger.read_bytes().splitlines(keepends=True)
        dadger.write_bytes(
            b"".join(line for line in lines if not line.startswith(b"FC  "))
        )

        result = run_decomp_preflight(deck)

        assert _cut_files_check(result).detail == "none declared"
        assert _MISSING_CUT_FILES_CODE not in {d.code for d in result.diagnostics}


_COUPLING_LABEL = "Coupling auxiliaries"
_COUPLING_PLANNER = "novomodelo_bridge.decomp.preflight.plan_case_coupling_auxiliaries"


def _deck_with_cut_files(decomp_mini_deck: Path, tmp_path: Path) -> Path:
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    (deck / "cortesh.dat").touch()
    (deck / "cortes.dat").touch()
    return deck


def _coupling_checks(result: PreflightResult) -> list[CheckItem]:
    return [c for c in result.checks if c.label == _COUPLING_LABEL]


class TestCouplingAuxiliariesCheck:
    def test_a_deck_with_cut_files_reports_the_auxiliaries_convert_plans(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)

        with patch(
            "novomodelo_bridge.decomp.fcf.coupling.read_cortesh",
            return_value=make_cortes_header((260, 262)),
        ):
            result = run_decomp_preflight(deck)

        [check] = _coupling_checks(result)
        assert (check.passed, check.detail) == (True, "1 coupling auxiliary planned")

    def test_a_deck_whose_cuts_need_no_auxiliary_says_so(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)

        with patch(
            "novomodelo_bridge.decomp.fcf.coupling.read_cortesh",
            return_value=make_cortes_header((260,)),
        ):
            result = run_decomp_preflight(deck)

        [check] = _coupling_checks(result)
        assert (check.passed, check.detail) == (
            True,
            "no coupling auxiliary is needed",
        )

    def test_a_refused_planning_fails_with_the_text_convert_reports_and_the_remedy(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)
        refusal = UnsupportedSourceError("x is not converted yet")

        with patch(_COUPLING_PLANNER, side_effect=refusal):
            result = run_decomp_preflight(deck)

        [check] = _coupling_checks(result)
        assert check.passed is False
        assert check.detail == (
            "x is not converted yet; convert decomp --no-fcf converts the deck "
            "without the boundary cuts"
        )
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-unsupported"]
        assert diagnostic.summary == str(refusal)

    def test_the_refusal_that_already_names_the_remedy_does_not_repeat_it(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)
        with pytest.raises(UnsupportedSourceError) as refused:
            coupling_auxiliary_id(1000)

        with patch(_COUPLING_PLANNER, side_effect=refused.value):
            result = run_decomp_preflight(deck)

        [check] = _coupling_checks(result)
        assert check.passed is False
        assert check.detail == str(refused.value)
        assert check.detail.count("--no-fcf") == 1
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT

    def test_a_field_parse_refusal_fails_the_item_and_the_other_checks_still_run(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)
        refusal = FieldParseError(
            "the inflow file has no terminal coupling fan "
            "(cenarios_calculados_com_postos_artificiais)",
            path="vazoes.rv0",
            field="cenarios_calculados_com_postos_artificiais",
        )

        with patch(_COUPLING_PLANNER, side_effect=refusal):
            result = run_decomp_preflight(deck)

        [check] = _coupling_checks(result)
        assert check.passed is False
        assert check.detail == (
            f"{refusal}; convert decomp --no-fcf converts the deck "
            "without the boundary cuts"
        )
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [diagnostic] = [d for d in result.diagnostics if d.code == "source-field-parse"]
        assert diagnostic.summary == str(refusal)
        assert result.checks.index(check) < len(result.checks) - 1

    def test_a_deck_without_cut_files_has_no_item(self, decomp_mini_deck: Path) -> None:
        with patch(_COUPLING_PLANNER) as planner:
            result = run_decomp_preflight(decomp_mini_deck)

        assert _coupling_checks(result) == []
        planner.assert_not_called()

    def test_without_an_effective_cadastro_the_item_is_skipped(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)
        (deck / "hidr.dat").write_bytes(b"")

        with patch(_COUPLING_PLANNER) as planner, pytest.warns(UserWarning):
            result = run_decomp_preflight(deck)

        assert _coupling_checks(result) == []
        planner.assert_not_called()

    def test_without_a_readable_scenario_tree_the_item_is_skipped(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _deck_with_cut_files(decomp_mini_deck, tmp_path)

        with (
            patch(_COUPLING_PLANNER) as planner,
            patch("idecomp.decomp.Vazoes.read", side_effect=ValueError("unreadable")),
        ):
            result = run_decomp_preflight(deck)

        assert _coupling_checks(result) == []
        planner.assert_not_called()


class TestOptionalInputAdvisory:
    """DECOMP adopts the shared
    :func:`novomodelo_bridge.core.preflight.optional_input_advisory` helper for all six
    optional ``DecompFiles`` fields, in place of the old two-field hard-coded
    loop.
    """

    @staticmethod
    def _files(tmp_path: Path, **overrides: Path | None) -> DecompFiles:
        return DecompFiles(
            revision="rv0",
            dadger=tmp_path / "dadger.rv0",
            vazoes=tmp_path / "vazoes.rv0",
            hidr=tmp_path / "hidr.dat",
            dadgnl=overrides.get("dadgnl"),
            renovaveis=overrides.get("renovaveis"),
            polinjus=overrides.get("polinjus"),
            libs_restricao_eletrica=overrides.get("libs_restricao_eletrica"),
            cortesh=overrides.get("cortesh"),
            cortes=overrides.get("cortes"),
            libs_index=overrides.get("libs_index"),
        )

    def test_reports_every_absent_decomp_optional(self, tmp_path: Path) -> None:
        files = self._files(tmp_path)

        checks, diagnostics = optional_input_advisory(files)

        assert len(checks) == 8
        assert all(check.passed for check in checks)
        [advisory] = diagnostics
        assert advisory.code == "optional-file-absent"
        assert advisory.severity is Severity.INFO
        assert advisory.table is not None

        reported = {row[0] for row in advisory.table.rows}
        assert reported == {
            "dadgnl",
            "renovaveis",
            "polinjus",
            "libs_restricao_eletrica",
            "cortesh",
            "cortes",
            "libs_index",
            "mlt",
        }

    def test_skips_present_decomp_optional(self, tmp_path: Path) -> None:
        files = self._files(tmp_path, dadgnl=tmp_path / "dadgnl.rv0")

        _checks, diagnostics = optional_input_advisory(files)

        [advisory] = diagnostics
        assert advisory.table is not None
        assert len(advisory.table.rows) == 7
        assert ["dadgnl"] not in advisory.table.rows

    def test_run_decomp_preflight_uses_the_shared_advisory_helper(self) -> None:
        source = inspect.getsource(run_decomp_preflight)
        assert "optional_input_advisory" in source
        assert '("dadgnl", "renovaveis")' not in source


class TestAcCoverageRegistry:
    """The resolver's ``APPLIED_AC_CLASSES`` registry and the reflected idecomp
    ``AC`` universe (``ALL_AC_CLASSES``) stay consistent with each other, and the
    derived deferred bucket is populated by enumerate-and-diff rather than a
    hand-maintained list — proven by three families
    (``NCHAVE``/``TIPERH``/``VERTJU``) the old blanket warning never named.
    """

    def test_coverage_registry_applied_classes_count_is_20(self) -> None:
        assert len(APPLIED_AC_CLASSES) == 20
        assert ACNPOSNW in APPLIED_AC_CLASSES

    def test_coverage_registry_applies_altefe(self) -> None:
        assert ACALTEFE in APPLIED_AC_CLASSES

    def test_coverage_registry_scalar_specs_subset_of_applied(self) -> None:
        scalar_classes = {spec.ac_class for spec in _SCALAR_AC_SPECS}
        assert scalar_classes <= APPLIED_AC_CLASSES

    def test_coverage_registry_applied_subset_of_all_ac_classes(self) -> None:
        assert APPLIED_AC_CLASSES <= ALL_AC_CLASSES

    def test_coverage_registry_all_ac_classes_has_at_least_25_members(self) -> None:
        # idecomp 1.13.0 exposes exactly 25; ``>=`` stays robust to a future add.
        assert len(ALL_AC_CLASSES) >= 25

    def test_coverage_registry_deferred_bucket_contains_uncovered_families(
        self,
    ) -> None:
        assert {ACNCHAVE, ACTIPERH, ACVERTJU} <= DEFERRED_AC_CLASSES
        assert DEFERRED_AC_CLASSES == ALL_AC_CLASSES - APPLIED_AC_CLASSES


_NO_LINKS = EffectiveCadastro(base=pd.DataFrame(), n_stages=1, stage_varying={})


class TestAcCoverage:
    """``_ac_coverage``'s two-bucket classification and its
    always-passing summary ``CheckItem`` plus per-bucket diagnostics.
    """

    def test_ac_coverage_mixed_presence_emits_all_three_diagnostics(self) -> None:
        present = pd.DataFrame({"codigo_usina": [1]})
        dadger = _FakeDadger({ACVOLMIN: present, ACCOTVAZ: present, ACALTEFE: present})
        report = CadastroResolutionReport(
            applied={"volume_minimo": 1},
            out_of_horizon=(
                OutOfHorizon(code=7, param="volume_minimo", mes=12, ano=2030),
            ),
        )

        checks, diagnostics = _ac_coverage(dadger, _NO_LINKS, report)

        assert len(checks) == 1
        assert checks[0].label == "AC cadastro-override coverage"
        assert checks[0].passed is True

        by_code = {d.code: d for d in diagnostics}
        assert set(by_code) == {
            "decomp-ac-overrides-applied",
            "decomp-ac-overrides-deferred",
            "decomp-ac-out-of-horizon",
        }
        assert by_code["decomp-ac-overrides-applied"].severity is Severity.INFO
        assert by_code["decomp-ac-overrides-deferred"].severity is Severity.WARNING
        assert by_code["decomp-ac-out-of-horizon"].severity is Severity.INFO

        def registers(code: str) -> list[object]:
            table = by_code[code].table
            assert table is not None
            return [row[0] for row in table.rows]

        assert "COTVAZ" in registers("decomp-ac-overrides-deferred")
        assert "ALTEFE" not in registers("decomp-ac-overrides-deferred")
        assert "ALTEFE" in registers("decomp-ac-overrides-applied")
        assert by_code[
            "decomp-ac-overrides-deferred"
        ] == ac_overrides_deferred_diagnostic(dadger)

        table = by_code["decomp-ac-out-of-horizon"].table
        assert table is not None
        assert table.columns == ["Code", "AC register", "Month", "Year"]
        assert table.rows == [[7, "VOLMIN", 12, 2030]]

    def test_ac_coverage_applied_only_emits_only_info_diagnostic(self) -> None:
        present = pd.DataFrame({"codigo_usina": [1]})
        dadger = _FakeDadger({ACVOLMIN: present})
        report = CadastroResolutionReport(
            applied={"volume_minimo": 1}, out_of_horizon=()
        )

        checks, diagnostics = _ac_coverage(dadger, _NO_LINKS, report)

        assert len(checks) == 1
        assert checks[0].passed is True
        assert len(diagnostics) == 1
        assert diagnostics[0].code == "decomp-ac-overrides-applied"
        assert diagnostics[0].severity is Severity.INFO

    def test_ac_coverage_warns_about_a_cascade_register_that_varies(self) -> None:
        """``check decomp`` raises the WARNING ``convert decomp`` raises for a
        temporal ``AC NUMJUS``, from the same builder."""
        base = pd.DataFrame({1: {"nome_usina": "FURNAS  "}}).T
        effective = EffectiveCadastro(
            base=base,
            n_stages=3,
            stage_varying={},
            downstream_links={1: (5, 5, 7)},
        )
        dadger = _FakeDadger({})
        report = CadastroResolutionReport(applied={}, out_of_horizon=())

        _checks, diagnostics = _ac_coverage(dadger, effective, report)

        expected = topology_varies_diagnostic(effective)
        assert expected is not None
        assert expected.code == "decomp-ac-topology-varies"
        assert expected.severity is Severity.WARNING
        assert diagnostics == [expected]

    def test_ac_coverage_empty_deck_emits_only_the_passing_summary(self) -> None:
        dadger = _FakeDadger({})
        report = CadastroResolutionReport(applied={}, out_of_horizon=())

        checks, diagnostics = _ac_coverage(dadger, _NO_LINKS, report)

        assert len(checks) == 1
        assert checks[0].passed is True
        assert diagnostics == []


#: The plants the synthetic special-constraint deck's FU, CQ and CV terms name.
_SC_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(21, 31, 40))


def _coverage(
    dadger: _SpecialConstraintRegisters,
    id_map: DecompIdMap,
    pumping_codes: frozenset[int],
    *,
    gnl_generation: dict[int, list[tuple[float, ...] | None]] | None = None,
    ct_submarkets: dict[int, frozenset[int]] | None = None,
    plant_names: dict[int, str] | None = None,
    diversion_codes: frozenset[int] | None = None,
) -> tuple[list[CheckItem], list[Diagnostic]]:
    """``_special_constraint_coverage``'s checks and diagnostics, with the
    deck's file names filled in and every GNL plant in subsystem 1."""
    checks, diagnostics, _census = _special_constraint_coverage(
        dadger,
        id_map,
        pumping_codes,
        gnl_generation=gnl_generation,
        gnl_submarkets=dict.fromkeys(gnl_generation or {}, 1),
        ct_submarkets={} if ct_submarkets is None else ct_submarkets,
        dadger_path="dadger.rv0",
        dadgnl_path="dadgnl.rv0",
        plant_names=plant_names,
        diversion_codes=diversion_codes,
    )
    return checks, diagnostics


class TestSpecialConstraintCoverage:
    """``_special_constraint_coverage``'s converted (RE/HQ/HV/HE,
    bounds-lowered vs generic-emitted) vs deferred (RHA)
    classification, and its summary ``CheckItem``.
    """

    @staticmethod
    def _synthetic_dadger(**extra: pd.DataFrame) -> _ConstraintFakeDadger:
        """One record per family: RE (FU), HV (VARM), and HQ (QDES, a
        diversion bound) lower to bounds; HE
        (always generic) is the only one that emits as a generic
        constraint — mirrors the register fixtures in
        ``test_decomp_constraint_registers.py``."""
        return _ConstraintFakeDadger(
            re=_decl((10, 1, 2)),
            fu=_coeff((10, 21, 1.0, 1, float("nan")), freq=True),
            hq=_decl((6, 1, 1)),
            cq=_coeff((6, 31, 1.0, 1, "QDES"), tipo=True),
            hv=_decl((7, 1, 2)),
            cv=_coeff((7, 40, 1.0, 1, "VARM"), tipo=True),
            lv=_lv((7, 1, 100.0, 900.0)),
            he=_he((8, 1, 20.0, 2, 0, 1, "PRODRHE.DAT", 3370.0, 1)),
            cm=_cm((8, 3, 1.0)),
            **extra,
        )

    @staticmethod
    def _rha_dadger() -> _ConstraintFakeDadger:
        """The synthetic deck plus one ``HA`` inflow constraint."""
        return TestSpecialConstraintCoverage._synthetic_dadger(
            ha=pd.DataFrame(
                [(1, 1, 2)],
                columns=["codigo_restricao", "estagio_inicial", "estagio_final"],
            )
        )

    def test_mixed_deck_emits_summary_plus_converted_and_deferred_diagnostics(
        self,
    ) -> None:
        dadger = self._rha_dadger()
        census = read_constraints(dadger)

        checks, diagnostics = _coverage(dadger, _SC_ID_MAP, frozenset())

        assert len(checks) == 1
        assert checks[0].label == "Special-constraint coverage"
        assert checks[0].passed is True

        by_code = {d.code: d for d in diagnostics}
        assert set(by_code) == {
            "decomp-special-constraints-converted",
            "decomp-rha-family-unconverted",
        }
        assert by_code["decomp-special-constraints-converted"].severity is (
            Severity.INFO
        )
        assert by_code["decomp-rha-family-unconverted"].severity is (Severity.WARNING)
        present_families = [fam for fam, records in census.by_family.items() if records]
        assert checks[0].detail == (
            f"{len(census.to_bounds)} records lowered to bounds, "
            f"{len(census.to_generic)} emitted as generic constraints, "
            f"{len(present_families)} families present in the deck"
        )

    def test_a_qdes_term_on_a_plant_without_a_diversion_fails_as_convert_stops(
        self,
    ) -> None:
        checks, diagnostics = _coverage(
            self._synthetic_dadger(),
            _SC_ID_MAP,
            frozenset(),
            diversion_codes=frozenset(),
        )

        assert [check.passed for check in checks] == [False]
        [diagnostic] = diagnostics
        assert diagnostic.code == "source-field-parse"
        assert "HQ 6" in diagnostic.summary

    def test_converted_counts_match_the_census_probe(self) -> None:
        dadger = self._synthetic_dadger()
        census = read_constraints(dadger)

        _checks, diagnostics = _coverage(dadger, _SC_ID_MAP, frozenset())

        converted = next(
            d for d in diagnostics if d.code == "decomp-special-constraints-converted"
        )
        # Probe — asserted against the census's own counts, never
        # a hard-coded oracle.
        assert converted.table is not None
        assert sum(int(str(row[1])) for row in converted.table.rows) == len(
            census.to_bounds
        )
        assert sum(int(str(row[2])) for row in converted.table.rows) == len(
            census.to_generic
        )
        assert len(census.to_bounds) == 3  # RE FU + HV VARM + HQ QDES
        assert len(census.to_generic) == 1  # HE (always generic)

    def test_a_constraint_on_a_missing_entity_is_left_out_as_convert_does(
        self,
    ) -> None:
        """``check decomp`` counts the screened census and raises the screen's
        WARNING, as ``convert decomp`` does."""
        dadger = self._synthetic_dadger()
        _, expected = drop_unknown_entities(
            read_constraints(dadger),
            hydro_codes=(),
            coupling_only_codes=(),
            thermal_codes=(),
            pumping_codes=(),
        )
        no_plants = DecompIdMap(bus_codes=(1,), bus_names=("SE",))

        checks, diagnostics = _coverage(dadger, no_plants, frozenset())

        converted, *unknown = diagnostics
        assert unknown == expected
        assert [d.code for d in unknown] == [
            "decomp-re-plant-not-operated",
            "decomp-rhq-plant-not-operated",
            "decomp-rhv-varm-plant-uncadastred",
        ]
        assert converted.title == "Special constraints converted (1)"
        assert converted.table is not None
        assert [row[0] for row in converted.table.rows] == ["HE"]
        assert checks[0].detail == (
            "0 records lowered to bounds, 1 emitted as generic constraints, "
            "4 families present in the deck"
        )

    def test_a_term_on_an_nw_plant_is_left_out_as_convert_does(self) -> None:
        """An ``NW`` plant is converted but not operated: its ``FU`` term is
        left out with the INFO, and the rest of its ``RE`` is kept."""
        dadger = _ConstraintFakeDadger(
            re=_decl((10, 1, 2)),
            fu=_coeff(
                (10, 21, 1.0, 1, float("nan")),
                (10, 40, 1.0, 1, float("nan")),
                freq=True,
            ),
        )
        id_map = DecompIdMap(
            bus_codes=(1,),
            bus_names=("SE",),
            hydro_codes=(21, 40),
            dormant_hydro_codes=(21,),
        )
        _, expected = drop_unknown_entities(
            read_constraints(dadger),
            hydro_codes=id_map.operated_hydro_codes,
            coupling_only_codes=id_map.idle_hydro_codes,
            thermal_codes=(),
            pumping_codes=(),
        )

        checks, diagnostics = _coverage(dadger, id_map, frozenset())

        converted, *left_out = diagnostics
        assert left_out == expected
        [note] = left_out
        assert note.code == "decomp-re-term-coupling-only-plant"
        assert note.severity is Severity.INFO
        assert note.table is not None
        assert note.table.rows == [[10, 21]]
        assert checks[0].detail is not None
        assert checks[0].detail.startswith("1 record lowered to bounds, 0 emitted")

    def test_conflicting_flow_restrictions_are_reported_as_convert_does(
        self,
    ) -> None:
        dadger = _qdef_ceiling_and_floor()
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(118,))
        hidr = pd.DataFrame({118: {"nome_usina": "BILLINGS    "}}).T
        hidr.index.name = "codigo_usina"
        effective = EffectiveCadastro(base=hidr, n_stages=2, stage_varying={})
        with collect() as converted:
            _read_constraint_census(
                dadger,
                effective,
                id_map,
                frozenset(),
                {},
                gnl_submarkets={},
                ct_submarkets={},
                dadger_path="dadger.rv0",
                dadgnl_path=None,
            )

        _checks, diagnostics = _coverage(
            dadger, id_map, frozenset(), plant_names={118: "BILLINGS"}
        )

        [expected] = converted
        assert expected.code == "decomp-conflicting-flow-restrictions"
        assert [d for d in diagnostics if d.code == expected.code] == [expected]

    def test_a_conflict_on_a_missing_pumping_station_is_not_reported(self) -> None:
        id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(118,))

        _checks, diagnostics = _coverage(
            _qdef_ceiling_and_floor(variable="QBOM"), id_map, frozenset()
        )

        assert [d.code for d in diagnostics] == ["decomp-rhq-qbom-no-station"]

    def test_deferred_rha_diagnostic_is_sourced_from_the_helper_verbatim(
        self,
    ) -> None:
        dadger = self._rha_dadger()
        expected = detect_unconverted_rha(dadger)
        assert expected is not None

        _checks, diagnostics = _coverage(dadger, _SC_ID_MAP, frozenset())

        rha_diagnostic = next(
            d for d in diagnostics if d.code == "decomp-rha-family-unconverted"
        )
        assert rha_diagnostic == expected

    def _gnl_dadger(self) -> _ConstraintFakeDadger:
        """The synthetic deck with an FT term on GNL plant 86, which has no CT
        record, beside the FU term of RE 10."""
        return self._synthetic_dadger(
            ft=_ft((10, 1, 86, 1.0, 1)),
            lu=_lu((10, 1, None, 900.0, None, 900.0, None, 900.0)),
        )

    def test_a_gnl_term_is_folded_as_convert_does(self) -> None:
        """The fold also lists the stage its generation differs by patamar in."""
        checks, diagnostics = _coverage(
            self._gnl_dadger(),
            _SC_ID_MAP,
            frozenset(),
            gnl_generation={86: [(100.0, 200.0, 300.0), (100.0, 200.0, 300.0)]},
        )

        assert checks[0].passed is True
        assert checks[0].detail == (
            "3 records lowered to bounds, 1 emitted as generic constraints, "
            "4 families present in the deck"
        )
        converted, note = diagnostics
        assert converted.code == "decomp-special-constraints-converted"
        assert note.code == "decomp-re-gnl-patamar-values"
        assert note.table is not None
        assert note.table.rows == [[10, 86, "0-1"]]

    def test_an_uncommanded_gnl_term_fails_the_check_as_convert_stops(self) -> None:
        checks, diagnostics = _coverage(
            self._gnl_dadger(),
            _SC_ID_MAP,
            frozenset(),
            gnl_generation={86: [(100.0, 200.0, 300.0), None]},
        )

        [check] = checks
        assert check.passed is False
        assert check.detail is not None
        assert "no dadgnl GL week starts in stage 2" in check.detail
        [diagnostic] = diagnostics
        assert diagnostic.code == "source-field-parse"
        assert diagnostic.severity is Severity.ERROR

    @pytest.mark.parametrize(
        ("ct_subsystem", "code", "detail"),
        [
            (1, "source-field-parse", "DECOMP requires distinct numbers"),
            (2, "source-unsupported", "tells thermals apart by number alone"),
        ],
    )
    def test_a_gnl_term_on_a_ct_number_fails_the_check_as_convert_stops(
        self, ct_subsystem: int, code: str, detail: str
    ) -> None:
        """A CT record giving GNL plant 86's number in the plant's own
        subsystem is a deck error; in another subsystem, an unsupported
        term."""
        checks, diagnostics = _coverage(
            self._gnl_dadger(),
            _SC_ID_MAP,
            frozenset(),
            gnl_generation={86: [(100.0, 200.0, 300.0), (100.0, 200.0, 300.0)]},
            ct_submarkets={86: frozenset({ct_subsystem})},
        )

        [check] = checks
        assert check.passed is False
        assert check.detail is not None
        assert detail in check.detail
        [diagnostic] = diagnostics
        assert diagnostic.code == code
        assert diagnostic.severity is Severity.ERROR

    def test_no_special_constraints_deck_emits_only_the_passing_summary(
        self,
    ) -> None:
        dadger = _ConstraintFakeDadger()

        checks, diagnostics = _coverage(dadger, _SC_ID_MAP, frozenset())

        assert len(checks) == 1
        assert checks[0].passed is True
        assert checks[0].detail == (
            "0 records lowered to bounds, 0 emitted as generic constraints, "
            "0 families present in the deck"
        )
        assert diagnostics == []


class _UnreadableDadgnl:
    @property
    def dadgnl(self) -> None:
        raise ValueError("gl declares a committed dispatch for code 99")


class _NoDadgnl:
    dadgnl = None


class TestGnlGenerationRead:
    """``check decomp`` reads the GNL commitments ``convert decomp`` folds
    into the ``RE`` limits, and fails when it cannot, as ``convert decomp``
    stops."""

    def test_a_deck_without_dadgnl_commands_nothing(self) -> None:
        generation, submarkets, checks, diagnostics = _gnl_generation_read(
            cast("DecompCase", _NoDadgnl()), [], ()
        )

        assert (generation, submarkets, checks, diagnostics) == ({}, {}, [], [])

    def test_an_unreadable_dadgnl_fails_the_check(self) -> None:
        generation, submarkets, checks, diagnostics = _gnl_generation_read(
            cast("DecompCase", _UnreadableDadgnl()), [], ()
        )

        assert (generation, submarkets) == (None, {})
        [check] = checks
        assert check.passed is False
        assert check.detail is not None
        assert "code 99" in check.detail
        [diagnostic] = diagnostics
        assert diagnostic.severity is Severity.ERROR


_GNL_PLANTS = ((86, 1, "SANTA CRUZ"), (224, 3, "PSERGIPE I"))


def _gnl_deck(decomp_mini_deck: Path, tmp_path: Path, blank_weeks: set[int]) -> Path:
    """A copy of the mini deck with two GNL plants and nine ``GL`` weeks from
    the study start, the last two past the horizon. The weeks in *blank_weeks*
    declare no patamar duration, and weeks 4 and 5, in the monthly stage,
    commit a different MW per patamar."""
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    lines = [
        f"TG {code:4d}   {bus}   {name:<10} 1"
        + "     0.0500.0    199.22  0.0500.0    199.22  0.0500.0    199.22 "
        for code, bus, name in _GNL_PLANTS
    ]
    lines += ["GS   1   3", "GS   2   4", "GS   3   4"]
    lines += [f"NL {code:4d}   {bus}   2" for code, bus, _ in _GNL_PLANTS]
    for code, bus, _ in _GNL_PLANTS:
        for week in range(1, 10):
            start = date(2026, 3, 14) + timedelta(weeks=week - 1)
            mw = ("100.0", " 50.0", "  0.0") if week in (4, 5) else ("  0.0",) * 3
            hours = ("   ",) * 3 if week in blank_weeks else ("24.", "67.", "77.")
            blocks = "     ".join(f"{g}  {h}" for g, h in zip(mw, hours, strict=True))
            lines.append(
                f"GL {code:4d}   {bus}   {week:2d}        {blocks} {start:%d%m%Y}"
            )
    (deck / "dadgnl.rv2").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return deck


class TestGnlWeeksWithoutBlockHours:
    """``check decomp`` folds the GNL commitments ``convert decomp`` folds: a
    ``GL`` week that declares no patamar duration takes the hours the
    conversion gives it."""

    @pytest.mark.parametrize(
        "blank_weeks",
        [
            pytest.param({8, 9}, id="past-the-horizon"),
            pytest.param({2}, id="in-a-weekly-stage"),
            pytest.param({5}, id="in-the-monthly-stage"),
        ],
    )
    def test_the_commitments_are_those_convert_folds(
        self, decomp_mini_deck: Path, tmp_path: Path, blank_weeks: set[int]
    ) -> None:
        case = DecompCase.from_directory(
            _gnl_deck(decomp_mini_deck, tmp_path, blank_weeks)
        )
        calendar = case.calendar
        assert case.dadgnl is not None
        model = read_gnl_model(case.dadgnl)
        assert model is not None
        with collect():
            filled = fill_undeclared_block_hours(model, calendar, None)

        generation, _submarkets, checks, _diagnostics = _gnl_generation_read(
            case, calendar, ()
        )

        assert checks == []
        assert generation == gnl_block_commitments(filled, calendar)

        shared = model.thermals[0].code
        generation, _submarkets, checks, diagnostics = _gnl_generation_read(
            case, calendar, (shared,)
        )

        assert generation is None
        [check] = checks
        assert check.passed is False
        assert check.detail is not None
        assert f"[{shared}]" in check.detail
        assert "CT" in check.detail
        [diagnostic] = diagnostics
        assert diagnostic.code == "source-field-parse"

    def test_a_deck_convert_converts_passes(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _gnl_deck(decomp_mini_deck, tmp_path, {5})
        convert_decomp_case(deck, tmp_path / "out", dry_run=True)

        result = run_decomp_preflight(deck)

        assert [check.label for check in result.checks if not check.passed] == []


_LIBS_FILE = "lib_restricao-eletrica-especial.csv"


def _libs_deck(decomp_mini_deck: Path, tmp_path: Path, text: str) -> Path:
    """A copy of the mini deck whose indices.csv names a LIBS electrical file
    holding *text*."""
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    with (deck / "indices.csv").open("a", encoding="utf-8") as index:
        index.write(f" RESTRICAO-ELETRICA-ESPECIAL ;eletricas ;{_LIBS_FILE}\n")
    (deck / _LIBS_FILE).write_text(text, encoding="utf-8")
    return deck


class TestLibsElectricalWarning:
    """``check decomp`` reads the LIBS electrical-constraint file as
    ``convert decomp`` does: it warns about what the read warns about and
    fails where the read stops."""

    def _run(
        self,
        decomp_mini_deck: Path,
        tmp_path: Path,
        cards: object | None,
        reader: MagicMock | None = None,
        *,
        text: str = "",
    ) -> PreflightResult:
        """Check the mini deck with a LIBS file holding *text*, whose cards are
        *cards* when given, read by *reader* in place of the real reader when
        given."""
        deck = _libs_deck(decomp_mini_deck, tmp_path, text)
        with ExitStack() as stack:
            if cards is not None:
                stack.enter_context(
                    patch.object(DecompCase, "libs_restricao_eletrica", new=cards)
                )
            if reader is not None:
                stack.enter_context(
                    patch(
                        "novomodelo_bridge.decomp.converters.libs_electrical"
                        ".read_libs_electrical",
                        new=reader,
                    )
                )
            return run_decomp_preflight(deck)

    def test_a_period_row_that_does_not_fit_its_restriction_warns_once(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        cards = StubRestricoes(
            restricao_eletrica_formula=re_formula((401, "ger_usih(1)")),
            restricao_eletrica_inequacao_periodo_patamar=re_inequacao_per_pat(
                (401, 1, 1, None, "ger_usih(1)", "<=", "10"),
            ),
        )

        result = self._run(decomp_mini_deck, tmp_path, cards)

        [unused] = [
            d
            for d in result.diagnostics
            if d.code == "decomp-electrical-period-rows-unused"
        ]
        assert unused.severity is Severity.WARNING
        assert unused.table is not None
        assert unused.table.rows == [
            ["RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR", 401]
        ]
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_lines_the_reader_keeps_as_text_are_warned_as_convert_does(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        result = self._run(
            decomp_mini_deck,
            tmp_path,
            None,
            text="& comentario\n\nrestricao-eletrica-formula; 1; ger_usih(1)\n",
        )

        [unread] = [d for d in result.diagnostics if d.code == UNREAD_LINES_CODE]
        assert unread.severity is Severity.WARNING
        assert unread.table is not None
        assert unread.table.rows == [["restricao-eletrica-formula; 1; ger_usih(1)"]]
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_a_file_whose_lines_are_all_read_raises_no_unread_warning(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        result = self._run(decomp_mini_deck, tmp_path, None, text="& comentario\n")

        assert UNREAD_LINES_CODE not in {d.code for d in result.diagnostics}

    def test_an_unreadable_file_fails_the_check(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        result = self._run(
            decomp_mini_deck,
            tmp_path,
            StubRestricoes(),
            MagicMock(side_effect=ValueError("restriction 7 is malformed")),
        )

        [readable] = [
            c
            for c in result.checks
            if c.label == "LIBS electrical restrictions readable"
        ]
        assert readable.passed is False
        assert readable.detail == "restriction 7 is malformed"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT

    def test_a_malformed_card_fails_the_check_naming_the_file_and_field(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        error = FieldParseError(
            "restriction 7 (HORIZONTE): estagio_inicio 3 after estagio_fim 2",
            field="estagio_inicio",
        )
        result = self._run(
            decomp_mini_deck, tmp_path, StubRestricoes(), MagicMock(side_effect=error)
        )

        [readable] = [
            c
            for c in result.checks
            if c.label == "LIBS electrical restrictions readable"
        ]
        assert readable.detail == f"{_LIBS_FILE}: {error}"
        [failure] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert failure.code == "source-field-parse"
        assert "field: estagio_inicio" in failure.notes


def _libs_restriction(code: int, formula: str) -> str:
    """The LIBS cards of restriction *code*: *formula* from stage 1 to 4,
    between 0 and 12000 on block 1."""
    return (
        f"RESTRICAO-ELETRICA-FORMULA; {code}; {formula}\n"
        f"RESTRICAO-ELETRICA-HORIZONTE-PERIODO; {code}; 1; 4\n"
        f"RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR; {code}; 1; 4; 1; 0; 12000\n"
    )


#: LIBS cards ``convert decomp`` refuses, each with the problem its message names.
_LIBS_REFUSED = [
    pytest.param(
        _libs_restriction(601, "ger_usih(1) + FLUXO"),
        "unknown name 'FLUXO'",
        id="unknown-name",
    ),
    pytest.param(
        _libs_restriction(601, "ger_usih(1, 2)"),
        "wrong number of arguments",
        id="wrong-arity",
    ),
    pytest.param(
        _libs_restriction(601, "se(val_demanda(1) > 0, ger_usih(1), 0)"),
        "novomodelo accepts a se whose branches differ only in constants and data",
        id="se-branches-with-different-terms",
    ),
    pytest.param(
        _libs_restriction(601, "se(ger_usih(1) > 0, 1, 2) + ger_usih(1)"),
        "a condition reads input data only, not a decision variable",
        id="condition-on-a-decision-variable",
    ),
    pytest.param(
        _libs_restriction(601, "se(disp_usih(1) > 0, 1, 2) + ger_usih(1)"),
        "a plant's availability (hydro_availability) in a condition",
        id="availability-in-a-condition",
    ),
    pytest.param(
        _libs_restriction(601, "ger_usih(1)")
        + "RESTRICAO-ELETRICA-REGRA-ATIVACAO; 1; se(val_demanda(1) > 0, 1, 2) > 1\n"
        + "RESTRICAO-ELETRICA-HABILITA; 601; 1\n",
        "novomodelo does not accept a se in an activation rule",
        id="se-in-an-activation-rule",
    ),
    pytest.param(
        _libs_restriction(601, "ger_usih(1) * ger_usih(1)"),
        "a product of two LP terms is not linear",
        id="not-linear",
    ),
    pytest.param(
        _libs_restriction(601, "re(602) + ger_usih(1)")
        + _libs_restriction(602, "re(601) + ger_usih(2)"),
        "electrical expressions form a cycle",
        id="cycle",
    ),
]


class TestLibsElectricalTranslation:
    """``check decomp`` translates the LIBS electrical cards as ``convert
    decomp`` does, writing nothing: it fails where the conversion stops on
    them, with its diagnostic, and warns as it warns. Check assembles the
    translation's inputs itself, so each case runs the whole conversion beside
    it."""

    @pytest.mark.parametrize(("text", "problem"), _LIBS_REFUSED)
    def test_cards_convert_refuses_fail_with_the_refusal(
        self, decomp_mini_deck: Path, tmp_path: Path, text: str, problem: str
    ) -> None:
        deck = _libs_deck(decomp_mini_deck, tmp_path, text)
        with pytest.raises(BridgeError) as refused:
            convert_decomp_case(deck, tmp_path / "out", dry_run=True)
        converted = diagnostic_from_exception(refused.value, context="Conversion")

        result = run_decomp_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert (failed.label, failed.detail) == (
            "LIBS electrical restrictions translatable",
            str(refused.value),
        )
        [checked] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert (checked.code, checked.summary, checked.notes) == (
            converted.code,
            converted.summary,
            converted.notes,
        )
        assert problem in checked.summary

    def test_cards_convert_translates_pass(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _libs_deck(
            decomp_mini_deck,
            tmp_path,
            _libs_restriction(601, "ger_usih(1) + ger_usih(2)"),
        )

        result = run_decomp_preflight(deck)

        # The mini deck's FC records name cut files it does not carry.
        assert {
            d.code for d in result.diagnostics if d.severity is Severity.WARNING
        } == {_CANAL_CODE, _MISSING_CUT_FILES_CODE, "decomp-spill-sill-not-modeled"}
        assert all(check.passed for check in result.checks)

    def test_the_warnings_convert_raises_are_raised(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = _libs_deck(
            decomp_mini_deck,
            tmp_path,
            _libs_restriction(601, "ger_usih(1) + ger_usih(999)")
            + _libs_restriction(602, "ger_usih(2) + demanda(1)"),
        )
        report = convert_decomp_case(deck, tmp_path / "out", dry_run=True)
        converted = [
            d for d in report.diagnostics if d.code.startswith("decomp-electrical-")
        ]

        result = run_decomp_preflight(deck)

        assert [d.code for d in converted] == [
            "decomp-electrical-bucket-a-unresolved",
            "decomp-electrical-demand-in-cmo",
        ]
        assert [
            d for d in result.diagnostics if d.code.startswith("decomp-electrical-")
        ] == converted
        assert result.verdict is PreflightVerdict.WARNINGS


class TestLoadFactorCheck:
    def test_runs_to_completion_and_returns_a_check_item(self) -> None:
        case = make_decomp_case(
            Path("unused"),
            dadger=_StubDadger(dp=_dp_frame()),
            calendar=_calendar_rv3(),
        )

        item = _load_factor_check(case, _ID_MAP)

        assert isinstance(item, CheckItem)
        assert item.label == "Load block factors reproduce the stage span"
        assert item.passed is True
