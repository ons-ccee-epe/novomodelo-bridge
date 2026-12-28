"""Unit tests for the pure preflight validation engine (``novomodelo_bridge.newave.preflight``)."""

from __future__ import annotations

import shutil
from dataclasses import fields
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from novomodelo_bridge.core.diagnostics import Severity, collect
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
)
from novomodelo_bridge.newave import preflight
from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.converters.constraints import (
    convert_electric_constraints,
    convert_flow_constraints,
)
from novomodelo_bridge.newave.converters.hydro import convert_hydros
from novomodelo_bridge.newave.converters.hydro.productivity import (
    compute_prodt_sin_mean,
)
from novomodelo_bridge.newave.converters.stochastic import (
    cadic_load_entries,
    read_cadic_records,
)
from novomodelo_bridge.newave.files import NewaveFiles
from novomodelo_bridge.newave.preflight import run_preflight
from novomodelo_bridge.newave.switches import DgerSwitches
from novomodelo_bridge.newave.transition_census import (
    horizon_summaries,
    shortened_horizon_diagnostic,
)
from tests.conftest import (
    MICROPENALIDADES_GUIDE_ENTRIES,
    make_nw_files,
    write_canal_floor_deck,
    write_flag,
    write_micropenalidades,
    write_rhq_overlay,
)

# Optional field names derived the same way the module does, so the "all present"
# fixture and the assertions stay in sync with the discovery dataclass.
_OPTIONAL_FIELDS = [
    f.name
    for f in fields(NewaveFiles)
    if f.name != "directory" and "None" in str(f.type)
]


_MINI_SISTEMA = Path(__file__).parents[1] / "decks" / "newave_mini" / "sistema.dat"


def _copy_mini_sistema(tmp_path: Path) -> Path:
    return Path(shutil.copy(_MINI_SISTEMA, tmp_path / "sistema.dat"))


def _all_optionals_present(tmp_path: Path) -> dict[str, Path | None]:
    """Every optional input resolved to a path under *tmp_path* (none absent).

    The electrical-constraint file and ``micropenalidades.dat``, optional inputs
    whose contents preflight reads, are written empty (an empty
    ``micropenalidades.dat`` reads as NEWAVE's defaults); ``sistema.dat``,
    whose deficit curves preflight reads, is the mini deck's.
    """
    _copy_mini_sistema(tmp_path)
    (tmp_path / "restricao_eletrica.dat").touch()
    (tmp_path / "micropenalidades.dat").touch()
    return {name: tmp_path / f"{name}.dat" for name in _OPTIONAL_FIELDS}


@pytest.fixture
def translations_stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the flow translation and the canal-plant floor check for decks of
    stub files, which hold no confhd.dat to build the id map or the productivity
    from; TestFlowTranslation and TestCanalFloorCheck run them on real decks."""
    monkeypatch.setattr(NewaveCase, "id_map", property(lambda _case: None))
    monkeypatch.setattr(
        "novomodelo_bridge.newave.converters.hydro.entity.canal_plant_floor_finding",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "novomodelo_bridge.newave.converters.hydro.productivity.compute_prodt_sin_mean",
        lambda _case: 1.0,
    )
    monkeypatch.setattr(
        "novomodelo_bridge.newave.converters.constraints.convert_flow_constraints",
        lambda *_args, **_kwargs: None,
    )


class TestRunPreflight:
    def test_missing_caso_yields_will_not_convert(self, tmp_path: Path) -> None:
        # An empty directory has no caso.dat: real discovery raises a
        # SourceFileError before any binary is parsed.
        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        error_codes = [
            diag.code for diag in result.diagnostics if diag.severity is Severity.ERROR
        ]
        assert "source-file-missing" in error_codes
        assert any(not check.passed for check in result.checks)

    @pytest.mark.usefixtures("translations_stubbed")
    def test_absent_optional_yields_ok_with_info_advisory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # All optionals present except cvar (left None): discovery succeeds, the
        # single absent optional is advisory-only and does not block or warn.
        present = _all_optionals_present(tmp_path)
        present["cvar"] = None
        files = make_nw_files(tmp_path, **present)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.OK
        info_codes = [
            diag.code for diag in result.diagnostics if diag.severity is Severity.INFO
        ]
        warning_codes = [
            diag.code
            for diag in result.diagnostics
            if diag.severity is Severity.WARNING
        ]
        assert "optional-file-absent" in info_codes
        assert "optional-file-absent" not in warning_codes
        assert all(check.passed for check in result.checks)

    @pytest.mark.usefixtures("translations_stubbed")
    def test_complete_case_yields_ok(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        # modif.dat and restricao-vazao.csv are present, and a dger.dat without
        # REST. DEFL. MAXIMA or REST.HID. VAZAO(RHQ) reads as off.
        switches = TestSwitchAdvisory._switches(
            restricao_defluencia=1, restricoes_rhq=1
        )
        monkeypatch.setattr(NewaveCase, "switches", property(lambda _case: switches))

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.OK
        assert result.diagnostics == []
        assert all(check.passed for check in result.checks)

    @pytest.mark.usefixtures("translations_stubbed")
    def test_tab_in_a_fixed_column_file_yields_warnings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))
        files.clast.write_text("    1 A\n\t2 B\n", encoding="utf-8")
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        switches = TestSwitchAdvisory._switches(
            restricao_defluencia=1, restricoes_rhq=1
        )
        monkeypatch.setattr(NewaveCase, "switches", property(lambda _case: switches))

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.WARNINGS
        assert [d.code for d in result.diagnostics] == ["source-tab-character"]
        assert all(check.passed for check in result.checks)

    def test_preflight_writes_no_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        before = sorted(p.name for p in tmp_path.iterdir())

        run_preflight(tmp_path)

        after = sorted(p.name for p in tmp_path.iterdir())
        assert after == before

    def test_missing_caso_writes_no_files(self, tmp_path: Path) -> None:
        before = sorted(p.name for p in tmp_path.iterdir())

        run_preflight(tmp_path)

        after = sorted(p.name for p in tmp_path.iterdir())
        assert after == before


class TestOptionalInputAdvisory:
    def test_optional_input_advisory_reports_every_absent_optional(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(tmp_path)  # every optional field left None

        checks, diagnostics = preflight.optional_input_advisory(files)

        assert len(checks) == len(_OPTIONAL_FIELDS)
        [advisory] = diagnostics
        assert advisory.severity is Severity.INFO
        assert advisory.code == "optional-file-absent"
        assert advisory.table is not None
        assert len(advisory.table.rows) == len(_OPTIONAL_FIELDS)
        assert all(
            check.detail == "absent (optional; conversion proceeds)" for check in checks
        )

    def test_optional_input_advisory_skips_present_optionals(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))

        assert preflight.optional_input_advisory(files) == ([], [])


class TestSwitchAdvisory:
    @staticmethod
    def _switches(**values: int) -> DgerSwitches:
        dger = MagicMock()
        for field, value in values.items():
            setattr(dger, field, value)
        return DgerSwitches.from_dger(dger)

    def test_present_input_switched_off_yields_info_and_passing_check(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(tmp_path, ghmin=tmp_path / "ghmin.dat")

        checks, diagnostics = preflight._switch_advisory(
            files, self._switches(considera_ghmin=0)
        )

        assert [c.label for c in checks] == ["dger.dat switches"]
        assert checks[0].passed and checks[0].detail == "1 present input switched off"
        assert [d.code for d in diagnostics] == ["dger-switch-off"]
        assert diagnostics[0].severity is Severity.INFO
        assert "ghmin.dat" in diagnostics[0].title

    def test_nothing_switched_off_yields_one_passing_check(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(tmp_path, ghmin=tmp_path / "ghmin.dat")

        checks, diagnostics = preflight._switch_advisory(files, self._switches())

        assert diagnostics == []
        assert checks[0].passed
        assert checks[0].detail == "every present optional input is switched on"

    def test_unreadable_dger_is_a_failed_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(_case: NewaveCase) -> DgerSwitches:
            raise ValueError("bad dger")

        files = make_nw_files(tmp_path)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        monkeypatch.setattr(NewaveCase, "switches", property(boom))

        result = run_preflight(tmp_path)

        [readable] = [c for c in result.checks if c.label == "dger.dat readable"]
        assert not readable.passed
        assert any(d.severity is Severity.ERROR for d in result.diagnostics)
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT

    @pytest.mark.usefixtures("translations_stubbed")
    def test_run_preflight_stays_ok_with_a_switched_off_input(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An INFO advisory never turns the verdict."""
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        switches = self._switches(
            agrupamento_livre=0, restricao_defluencia=1, restricoes_rhq=1
        )
        monkeypatch.setattr(NewaveCase, "switches", property(lambda _case: switches))

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.OK
        assert [d.code for d in result.diagnostics] == ["dger-switch-off"]


class TestElectricFileAdvisory:
    """``check newave`` reads the electrical-constraint file as ``convert
    newave`` does, when ``dger.dat`` lets the conversion read it."""

    def _run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        text: str,
        switches: DgerSwitches | None = None,
    ) -> PreflightResult:
        _copy_mini_sistema(tmp_path)
        libs_file = tmp_path / "restricao-eletrica.csv"
        libs_file.write_text(text, encoding="utf-8")
        files = make_nw_files(tmp_path, restricao_eletrica=libs_file)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        if switches is not None:
            monkeypatch.setattr(
                NewaveCase, "switches", property(lambda _case: switches)
            )
        return run_preflight(tmp_path)

    def test_lines_the_reader_keeps_as_text_are_warned_as_convert_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self._run(
            tmp_path,
            monkeypatch,
            "& comentario\n\nre;2;1.0ger_usih(10)\n"
            "RESTRICAO-ELETRICA-FORMULA;3;ger_usih(10)\n",
        )

        [unread] = [d for d in result.diagnostics if d.code == UNREAD_LINES_CODE]
        assert unread.severity is Severity.WARNING
        assert unread.table is not None
        assert unread.table.rows == [
            ["re;2;1.0ger_usih(10)"],
            ["RESTRICAO-ELETRICA-FORMULA;3;ger_usih(10)"],
        ]
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_a_file_whose_lines_are_all_read_raises_no_unread_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self._run(tmp_path, monkeypatch, "& comentario\n")

        assert UNREAD_LINES_CODE not in {d.code for d in result.diagnostics}
        assert result.verdict is PreflightVerdict.OK

    def test_a_file_switched_off_in_dger_is_not_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self._run(
            tmp_path,
            monkeypatch,
            "re;2;1.0ger_usih(10)\n",
            TestSwitchAdvisory._switches(restricoes_eletricas_especiais=0),
        )

        assert "dger-switch-off" in {d.code for d in result.diagnostics}
        assert UNREAD_LINES_CODE not in {d.code for d in result.diagnostics}
        assert result.verdict is PreflightVerdict.OK

    def test_an_unreadable_file_fails_the_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(_case: NewaveCase) -> None:
            raise ValueError("restriction 7 is malformed")

        monkeypatch.setattr(NewaveCase, "restricao_eletrica", property(boom))

        result = self._run(tmp_path, monkeypatch, "")

        [readable] = [
            c
            for c in result.checks
            if c.label == "LIBS electrical restrictions readable"
        ]
        assert readable.passed is False
        assert readable.detail == "restriction 7 is malformed"
        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT


@pytest.mark.usefixtures("translations_stubbed")
class TestDeficitCurveCheck:
    """``check newave`` prices the deficit curves as ``convert newave`` does."""

    _LABEL = "Deficit curve of each submarket in sistema.dat"

    def test_the_mini_deck_deficit_curve_passes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = make_nw_files(tmp_path, **_all_optionals_present(tmp_path))
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)

        result = run_preflight(tmp_path)

        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is True
        assert check.detail == "4 submarkets priced"

    def test_a_deck_convert_refuses_for_its_deficit_curve_will_not_convert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        present = _all_optionals_present(tmp_path)
        # A declared count of 3 leaves tier 3, priced 0000.00, unpriced.
        sistema = tmp_path / "sistema.dat"
        lines = sistema.read_text(encoding="latin-1").splitlines(keepends=True)
        count_line = lines.index(" NUMERO DE PATAMARES DE DEFICIT\n") + 2
        lines[count_line] = "   3\n"
        sistema.write_text("".join(lines), encoding="latin-1")
        files = make_nw_files(tmp_path, **present)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is False
        assert "source-field-parse" in {d.code for d in result.diagnostics}

    def test_a_submarket_code_the_reader_cannot_parse_will_not_convert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        present = _all_optionals_present(tmp_path)
        sistema = tmp_path / "sistema.dat"
        lines = sistema.read_text(encoding="latin-1").splitlines(keepends=True)
        [row] = [i for i, line in enumerate(lines) if line.startswith(" 2   SUL")]
        lines[row] = "ab" + lines[row][2:]
        sistema.write_text("".join(lines), encoding="latin-1")
        files = make_nw_files(tmp_path, **present)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)

        result = run_preflight(tmp_path)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is False
        assert check.detail is not None
        assert "no readable code" in check.detail
        assert [d.code for d in result.diagnostics if d.severity is Severity.ERROR] == [
            "source-field-parse"
        ]


@pytest.mark.usefixtures("translations_stubbed")
class TestMicropenaltyCheck:
    """``check newave`` reads ``micropenalidades.dat`` as ``convert newave`` does."""

    _LABEL = "Micro-penalties in micropenalidades.dat"

    @staticmethod
    def _guide_entries_with(label: str, value: str) -> list[tuple[str, str]]:
        return [
            (entry, value if entry == label else given)
            for entry, given in MICROPENALIDADES_GUIDE_ENTRIES
        ]

    @staticmethod
    def _run(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entries: list[tuple[str, str]] | None,
    ) -> PreflightResult:
        present = _all_optionals_present(tmp_path)
        if entries is None:
            present["micropenalidades"] = None
        else:
            write_micropenalidades(tmp_path / "micropenalidades.dat", entries)
        files = make_nw_files(tmp_path, **present)
        monkeypatch.setattr(preflight.NewaveFiles, "from_directory", lambda _src: files)
        switches = TestSwitchAdvisory._switches(
            restricao_defluencia=1, restricoes_rhq=1
        )
        monkeypatch.setattr(NewaveCase, "switches", property(lambda _case: switches))
        return run_preflight(tmp_path)

    def test_a_zero_exchange_micro_penalty_will_not_convert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entries = self._guide_entries_with("INTERCAMBIO", ".000000")

        result = self._run(tmp_path, monkeypatch, entries)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is False
        assert check.detail is not None
        assert "INTERCAMBIO" in check.detail
        assert [d.code for d in result.diagnostics if d.severity is Severity.ERROR] == [
            "source-unsupported"
        ]

    def test_a_negative_micro_penalty_will_not_convert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entries = self._guide_entries_with("VERTIMENTO FIO DAGUA", "-.00010")

        result = self._run(tmp_path, monkeypatch, entries)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is False
        assert [d.code for d in result.diagnostics if d.severity is Severity.ERROR] == [
            "source-field-parse"
        ]

    def test_the_guide_deck_micro_penalties_pass_and_are_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self._run(tmp_path, monkeypatch, list(MICROPENALIDADES_GUIDE_ENTRIES))

        assert result.verdict is PreflightVerdict.OK
        [check] = [c for c in result.checks if c.label == self._LABEL]
        assert check.passed is True
        assert [(d.code, d.severity) for d in result.diagnostics] == [
            ("newave-micropenalties-read", Severity.INFO)
        ]

    def test_an_absent_micropenalidades_file_adds_no_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = self._run(tmp_path, monkeypatch, None)

        assert all(c.label != self._LABEL for c in result.checks)
        assert not [
            d.code
            for d in result.diagnostics
            if d.code.startswith(("micropenalidades-", "newave-micropenalties-"))
        ]


def _study_codes(result: PreflightResult) -> list[str]:
    return [d.code for d in result.diagnostics if d.code.startswith("study-")]


def _horizon_checks(result: PreflightResult) -> list[CheckItem]:
    return [c for c in result.checks if c.label == "Study horizon"]


class TestHorizonAdvisory:
    """``check newave`` reads the horizon of --study-months and
    --post-study-months as ``convert newave`` does, and reports the summaries
    ``convert newave`` reports, without the per-file counts."""

    def test_without_the_options_no_horizon_check_runs(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck)

        assert _horizon_checks(result) == []
        assert _study_codes(result) == []

    @pytest.mark.parametrize(
        "post_study_months", [None, 24], ids=["n-only", "with-post-study"]
    )
    def test_study_months_above_the_deck_will_not_convert(
        self, newave_mini_deck: Path, post_study_months: int | None
    ) -> None:
        result = run_preflight(
            newave_mini_deck, study_months=54, post_study_months=post_study_months
        )

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert failed.label == "Study horizon"
        assert failed.detail is not None
        assert "53" in failed.detail
        [error] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert error.code == "study-months-out-of-range"
        assert not any(c.startswith("study-horizon-") for c in _study_codes(result))

    def test_shortened_study_reports_the_summary_without_counts(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck, study_months=36)

        assert result.verdict is run_preflight(newave_mini_deck).verdict
        [check] = _horizon_checks(result)
        assert check.passed
        assert check.detail == "36 of the deck's 53 study months"
        assert _study_codes(result) == ["study-horizon-shortened"]
        [summary] = [d for d in result.diagnostics if d.code.startswith("study-")]
        assert summary.severity is Severity.INFO
        horizon = NewaveCase.from_directory(newave_mini_deck, study_months=36).horizon
        assert summary.summary == shortened_horizon_diagnostic(horizon, None).summary
        assert "Changes dated" not in summary.summary

    def test_study_months_at_the_deck_length_reports_no_summary(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck, study_months=53)

        [check] = _horizon_checks(result)
        assert check.passed
        assert check.detail == "53 of the deck's 53 study months"
        assert _study_codes(result) == []

    @pytest.mark.parametrize(
        ("post_study_months", "detail"),
        [
            pytest.param(0, "0 post-study months where the deck has 60", id="q-zero"),
            pytest.param(24, "24 post-study months where the deck has 60", id="q-cut"),
            pytest.param(
                18, "18 post-study months where the deck has 60", id="q-part-year"
            ),
        ],
    )
    def test_post_study_months_reports_the_summary_without_counts(
        self, newave_mini_deck: Path, post_study_months: int, detail: str
    ) -> None:
        result = run_preflight(newave_mini_deck, post_study_months=post_study_months)

        assert result.verdict is run_preflight(newave_mini_deck).verdict
        [check] = _horizon_checks(result)
        assert check.passed
        assert check.detail == detail
        assert _study_codes(result) == ["study-horizon-post-study-changed"]
        [summary] = [d for d in result.diagnostics if d.code.startswith("study-")]
        assert summary.severity is Severity.INFO
        horizon = NewaveCase.from_directory(
            newave_mini_deck, post_study_months=post_study_months
        ).horizon
        assert summary.summary == horizon_summaries(horizon, None)[0].summary
        assert "Changes dated" not in summary.summary

    def test_post_study_months_at_the_decks_value_reports_no_summary(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck, post_study_months=60)

        [check] = _horizon_checks(result)
        assert check.passed
        assert check.detail == "60 post-study months where the deck has 60"
        assert _study_codes(result) == []

    def test_both_options_report_each_summary_once(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck, study_months=36, post_study_months=24)

        [check] = _horizon_checks(result)
        assert check.passed
        assert check.detail == (
            "36 of the deck's 53 study months; "
            "24 post-study months where the deck has 60"
        )
        assert _study_codes(result) == [
            "study-horizon-shortened",
            "study-horizon-post-study-changed",
        ]
        assert not any(
            "Changes dated" in d.summary
            for d in result.diagnostics
            if d.code.startswith("study-")
        )


def _restriction(code: int, formula: str, limits: str = "0;5000") -> str:
    """The restricao-eletrica.csv records of constraint *code*: *formula*
    from 2026/08 to 2026/12, between the lower and upper limit of *limits* on
    block 1."""
    return (
        f"RE;{code};{formula}\n"
        f"RE-HORIZ-PER;{code};2026/08;2026/12\n"
        f"RE-LIM-FORM-PER-PAT;{code};2026/08;2026/12;1;{limits}\n"
    )


#: Constraints ``convert newave`` refuses, each with the problem its message names.
_REFUSED = [
    pytest.param(
        _restriction(1, "ger_usih(4) + FLUXO"),
        "unknown name 'FLUXO'",
        id="unknown-name",
    ),
    pytest.param(
        _restriction(1, "ger_usih(4, 2)"),
        "wrong number of arguments",
        id="wrong-arity",
    ),
    pytest.param(
        _restriction(1, "se(demanda(1) > 10, ger_usih(4), ger_usih(20))"),
        "novomodelo accepts a se whose branches differ only in constants and data",
        id="se-branches-with-different-terms",
    ),
    pytest.param(
        _restriction(1, "se(ger_usih(4) > 0, 1, 0) + ger_usih(20)"),
        "a condition reads input data only, not a decision variable",
        id="condition-on-a-decision-variable",
    ),
    pytest.param(
        _restriction(1, "ger_usih(4) * ger_usih(20)"),
        "a product of two LP terms is not linear",
        id="not-linear",
    ),
    pytest.param(
        _restriction(1, "re(2) + ger_usih(4)")
        + _restriction(2, "re(1) + ger_usih(20)"),
        "electrical expressions form a cycle",
        id="cycle",
    ),
    pytest.param(
        _restriction(1, "ger_usih(4)", ";se(demanda(1) < 1000, 10000, 8500)"),
        "a limit written as an expression",
        id="limit-written-as-an-expression",
    ),
]


class TestElectricTranslation:
    """``check newave`` runs ``convert newave``'s electric-constraint step
    on a restricao-eletrica.csv that holds records, writing nothing: it fails
    where the step stops, with the step's diagnostic, and warns as the step
    warns."""

    @staticmethod
    def _deck(newave_mini_deck: Path, tmp_path: Path, text: str) -> Path:
        """A copy of the mini deck whose indices.csv names a
        restricao-eletrica.csv holding *text*."""
        deck = tmp_path / "deck"
        shutil.copytree(newave_mini_deck, deck)
        with (deck / "indices.csv").open("a", encoding="utf-8") as index:
            index.write("RESTRICAO-ELETRICA-ESPECIAL ; ; restricao-eletrica.csv\n")
        (deck / "restricao-eletrica.csv").write_text(text, encoding="utf-8")
        return deck

    @pytest.mark.parametrize(("text", "problem"), _REFUSED)
    def test_a_constraint_convert_refuses_fails_with_the_refusal(
        self, newave_mini_deck: Path, tmp_path: Path, text: str, problem: str
    ) -> None:
        deck = self._deck(newave_mini_deck, tmp_path, text)
        case = NewaveCase.from_directory(deck)
        with pytest.raises(BridgeError) as refused:
            convert_electric_constraints(case, case.id_map)
        converted = diagnostic_from_exception(refused.value, context="Conversion")

        result = run_preflight(deck)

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

    def test_constraints_convert_converts_pass(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck, tmp_path, _restriction(1, "ger_usih(4) + ger_usih(20)")
        )

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.OK
        assert all(check.passed for check in result.checks)

    def test_the_warnings_convert_raises_are_raised(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck,
            tmp_path,
            _restriction(1, "ger_usih(4) + ger_usih(9999)")
            + _restriction(2, "ger_usih(20) + demanda(1)")
            + _restriction(3, "disp_usih(4) * ger_usih(4)"),
        )
        case = NewaveCase.from_directory(deck)
        id_map = case.id_map
        with collect() as converted:
            convert_electric_constraints(case, id_map)

        result = run_preflight(deck)

        assert [d.code for d in converted] == [
            "electric-constraint-hydro-unmapped",
            "electric-constraint-term-unsupported",
            "electric-constraint-demand-in-cmo",
        ]
        assert [
            d for d in result.diagnostics if d.code.startswith("electric-constraint-")
        ] == converted
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_a_note_the_step_raises_again_is_reported_once(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck,
            tmp_path,
            "re;9;ger_usih(4)\n" + _restriction(1, "ger_usih(4) + ger_usih(20)"),
        )

        result = run_preflight(deck)

        assert [d.code for d in result.diagnostics].count(UNREAD_LINES_CODE) == 1
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_an_input_the_step_reports_switched_off_is_reported_once(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck, tmp_path, _restriction(1, "ger_usih(4) + ger_usih(20)")
        )
        (deck / "re.dat").write_text("", encoding="utf-8")
        dger = deck / "dger.dat"
        dger.write_bytes(
            dger.read_bytes().replace(
                b"RESTRICOES ELETRICAS    1", b"RESTRICOES ELETRICAS    0"
            )
        )

        result = run_preflight(deck)

        assert [d.code for d in result.diagnostics].count("dger-switch-off") == 1

    def test_study_months_above_the_deck_skips_the_translation(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck, tmp_path, _restriction(1, "ger_usih(4) + ger_usih(20)")
        )

        result = run_preflight(deck, study_months=54)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [error] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert error.code == "study-months-out-of-range"
        labels = [c.label for c in result.checks]
        assert "LIBS electrical restrictions translatable" not in labels
        assert "dger.dat switches" in labels

    def test_the_translation_runs_on_the_shortened_horizon(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck, tmp_path, _restriction(1, "ger_usih(4) + ger_usih(20)")
        )

        with patch(
            "novomodelo_bridge.newave.converters.constraints.convert_electric_constraints",
            wraps=convert_electric_constraints,
        ) as spy:
            run_preflight(deck, study_months=36)

        spy.assert_called_once()
        assert spy.call_args.args[0].horizon.study_months == 36

    def test_the_translation_runs_on_the_post_study_horizon(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck, tmp_path, _restriction(1, "ger_usih(4) + ger_usih(20)")
        )

        with patch(
            "novomodelo_bridge.newave.converters.constraints.convert_electric_constraints",
            wraps=convert_electric_constraints,
        ) as spy:
            run_preflight(deck, post_study_months=18)

        spy.assert_called_once()
        case = spy.call_args.args[0]
        assert case.post_study_months == 18
        assert case.horizon.total_stages == 71


class TestFlowTranslation:
    """``check newave`` runs ``convert newave``'s flow-constraint step on a
    restricao-vazao.csv that ``dger.dat`` switches on, writing nothing: it
    fails where the step stops, with the step's diagnostic, and warns as the
    step warns."""

    _LABEL = "LIBS flow restrictions translatable"
    _LPP = (
        "&RHQ-LS-LPP-VOLI; cod_rest; indice_reta; coef_angular; coef_linear\n"
        "RHQ-LS-LPP-VOLI ; 1; 1; 0.5; 100.0\n"
    )

    @staticmethod
    def _deck(
        tmp_path: Path, *, formula: str | None = None, extra: str = "", switch: int = 1
    ) -> Path:
        """The RHQ overlay deck with constraint 1's formula replaced by
        *formula*, *extra* appended to its restricao-vazao.csv and
        ``REST.HID. VAZAO(RHQ)`` set to *switch*, each when given."""
        deck = write_rhq_overlay(tmp_path / "deck")
        flow = deck / "restricao-vazao.csv"
        text = flow.read_text(encoding="utf-8")
        if formula is not None:
            text = text.replace("qdef(20) + qdef(21)", formula)
        flow.write_text(text + extra, encoding="utf-8")
        write_flag(deck / "dger.dat", "REST.HID. VAZAO(RHQ)", 21, switch)
        return deck

    @staticmethod
    def _convert(deck: Path) -> None:
        case = NewaveCase.from_directory(deck)
        convert_flow_constraints(
            case, case.id_map, prod_media_sin=compute_prodt_sin_mean(case)
        )

    def test_a_constraint_convert_refuses_fails_with_the_refusal(
        self, tmp_path: Path
    ) -> None:
        deck = self._deck(tmp_path, formula="ger_usih(4)")
        with pytest.raises(FieldParseError) as refused:
            self._convert(deck)
        converted = diagnostic_from_exception(refused.value, context="Conversion")

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert (failed.label, failed.detail) == (self._LABEL, str(refused.value))
        [checked] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert (checked.code, checked.summary, checked.notes) == (
            converted.code,
            converted.summary,
            converted.notes,
        )

    def test_lpp_flow_constraints_fail_as_not_converted_yet(
        self, tmp_path: Path
    ) -> None:
        deck = self._deck(tmp_path, extra=self._LPP)
        with pytest.raises(UnsupportedSourceError) as refused:
            self._convert(deck)

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert (failed.label, failed.detail) == (self._LABEL, str(refused.value))
        assert failed.detail is not None
        assert "not converted yet" in failed.detail

    def test_a_constraint_convert_accepts_adds_no_item_and_no_finding(
        self, tmp_path: Path
    ) -> None:
        result = run_preflight(self._deck(tmp_path))

        assert self._LABEL not in [c.label for c in result.checks]
        assert not [
            d for d in result.diagnostics if d.code.startswith("rhq-constraint-")
        ]

    def test_the_warnings_convert_raises_are_raised(self, tmp_path: Path) -> None:
        deck = self._deck(tmp_path, formula="qdef(20) + qdef(9999)")
        with collect() as converted:
            self._convert(deck)
        raised = [d for d in converted if d.code.startswith("rhq-constraint-")]

        result = run_preflight(deck)

        assert [d.code for d in raised] == ["rhq-constraint-skipped"]
        assert [
            d for d in result.diagnostics if d.code.startswith("rhq-constraint-")
        ] == raised
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_a_file_switched_off_in_dger_is_not_translated(
        self, tmp_path: Path
    ) -> None:
        result = run_preflight(self._deck(tmp_path, formula="ger_usih(4)", switch=0))

        assert self._LABEL not in [c.label for c in result.checks]
        [off] = [d for d in result.diagnostics if d.code == "dger-switch-off"]
        assert "restricao-vazao.csv" in off.title

    def test_the_mini_deck_adds_no_item(self, newave_mini_deck: Path) -> None:
        result = run_preflight(newave_mini_deck)

        assert self._LABEL not in [c.label for c in result.checks]

    def test_study_months_above_the_deck_skips_the_translation(
        self, tmp_path: Path
    ) -> None:
        result = run_preflight(
            self._deck(tmp_path, formula="ger_usih(4)"), study_months=54
        )

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert self._LABEL not in [c.label for c in result.checks]


class TestCanalFloorCheck:
    """``check newave`` reports the canal plants with a minimum outflow as
    ``convert newave`` does, reading ``modif.dat`` without the findings the
    conversion raises about it, and fails where the ``CDESVIO`` records cannot
    be read."""

    _LABEL = "modif.dat diversion records readable"
    _CODE = "hydro-canal-plant-outflow-floor"
    _BILLINGS = " USINA    118                               BILLINGS"
    _SERRA_FACAO = " USINA     21                               SERRA FACAO"
    _ROW = [118, "BILLINGS", 119, "HENRY BORDEN", 15.0, "VAZMIN"]

    def test_a_canal_plant_with_a_floor_is_warned_as_convert_warns(
        self, tmp_path: Path
    ) -> None:
        deck = write_canal_floor_deck(
            tmp_path / "deck",
            self._BILLINGS,
            " VAZMIN       15",
            " CDESVIO 119 100.",
            " NUMBAS        3",
            self._SERRA_FACAO,
            " VAZMIN        7",
        )
        case = NewaveCase.from_directory(deck)
        with collect() as converted:
            convert_hydros(case, case.id_map)

        result = run_preflight(deck)

        [warning] = [d for d in result.diagnostics if d.code == self._CODE]
        assert warning.severity is Severity.WARNING
        assert warning.table is not None
        assert warning.table.rows == [self._ROW]
        assert [d for d in converted if d.code == self._CODE] == [warning]
        assert {d.code for d in converted} >= {
            "modif-block-skipped-unmodified-plant",
            "modif-permanent-override-unsupported",
        }
        assert not [
            d for d in result.diagnostics if d.code.startswith(("modif-", "diversion-"))
        ]
        assert result.verdict is PreflightVerdict.WARNINGS

    def test_a_canal_switch_off_in_dger_is_not_warned(self, tmp_path: Path) -> None:
        deck = write_canal_floor_deck(
            tmp_path / "deck",
            self._BILLINGS,
            " VAZMIN       15",
            " CDESVIO 119 100.",
            canal_desvio=0,
        )

        result = run_preflight(deck)

        assert self._CODE not in {d.code for d in result.diagnostics}
        assert all(check.passed for check in result.checks)

    @pytest.mark.parametrize("canal_desvio", [1, 0])
    def test_a_record_convert_refuses_fails_with_the_refusal(
        self, tmp_path: Path, canal_desvio: int
    ) -> None:
        deck = write_canal_floor_deck(
            tmp_path / "deck",
            self._BILLINGS,
            " CDESVIO 118 100.",
            canal_desvio=canal_desvio,
        )
        case = NewaveCase.from_directory(deck)
        with pytest.raises(FieldParseError) as refused:
            convert_hydros(case, case.id_map)
        converted = diagnostic_from_exception(refused.value, context="Conversion")

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert (failed.label, failed.detail) == (self._LABEL, str(refused.value))
        assert "diverts to itself" in str(refused.value)
        [checked] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert (checked.code, checked.summary, checked.notes) == (
            converted.code,
            converted.summary,
            converted.notes,
        )

    def test_study_months_above_the_deck_skips_the_check(self, tmp_path: Path) -> None:
        deck = write_canal_floor_deck(
            tmp_path / "deck", self._BILLINGS, " CDESVIO 118 100."
        )

        result = run_preflight(deck, study_months=54)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert self._LABEL not in [c.label for c in result.checks]

    def test_the_mini_deck_is_not_warned_and_adds_no_item(
        self, newave_mini_deck: Path
    ) -> None:
        result = run_preflight(newave_mini_deck)

        assert self._CODE not in {d.code for d in result.diagnostics}
        assert self._LABEL not in [c.label for c in result.checks]


class TestAdditionalLoadCheck:
    """``check newave`` reads ``c_adic.dat`` and builds its loads as ``convert
    newave`` does, writing nothing: it fails where the conversion refuses a
    record."""

    _LABEL = "c_adic.dat additional loads convertible"

    @staticmethod
    def _deck(
        newave_mini_deck: Path, tmp_path: Path, *records: tuple[int, str, str]
    ) -> Path:
        """A copy of the mini deck with a c_adic.dat giving each
        ``(subsystem, razão, MW)`` that MW in every month of 2027."""
        deck = tmp_path / "deck"
        shutil.copytree(newave_mini_deck, deck)
        lines = [" XXX", "       XXXJAN."]
        for subsystem, reason, value in records:
            lines.append(f" {subsystem:>3} {'':<10}      {reason}")
            lines.append("2027  " + f"{value:>8}" * 12)
        lines.append(" 999")
        (deck / "c_adic.dat").write_text("\n".join(lines) + "\n", encoding="latin-1")
        return deck

    @pytest.mark.parametrize(
        ("records", "problem"),
        [
            pytest.param(
                [(1, "EXPORTACAO ARG", "10.")], "has no load code", id="unknown-reason"
            ),
            pytest.param([(1, "ANDE", "-4.")], "negative value", id="negative-value"),
            pytest.param(
                [(1, "MMGD SE", "10."), (1, "MMGD BASE", "5.")],
                "take the same load id",
                id="two-reasons-one-id",
            ),
        ],
    )
    def test_a_record_convert_refuses_fails_with_the_refusal(
        self,
        newave_mini_deck: Path,
        tmp_path: Path,
        records: list[tuple[int, str, str]],
        problem: str,
    ) -> None:
        deck = self._deck(newave_mini_deck, tmp_path, *records)
        case = NewaveCase.from_directory(deck)
        with pytest.raises(UnsupportedSourceError) as refused:
            cadic_load_entries(case, case.id_map, read_cadic_records(case), [])
        converted = diagnostic_from_exception(refused.value, context="Conversion")

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        [failed] = [c for c in result.checks if not c.passed]
        assert (failed.label, failed.detail) == (self._LABEL, str(refused.value))
        [checked] = [d for d in result.diagnostics if d.severity is Severity.ERROR]
        assert (checked.code, checked.summary, checked.notes) == (
            converted.code,
            converted.summary,
            converted.notes,
        )
        assert problem in checked.summary

    def test_reasons_convert_converts_pass(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(
            newave_mini_deck,
            tmp_path,
            (1, "ANDE", "10."),
            (1, "CONS.ITAIPU", "18."),
            (1, "MMGD SE", "5."),
            (2, "MMGD SUL", "5."),
        )

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.OK
        assert all(check.passed for check in result.checks)

    def test_a_deck_without_c_adic_adds_no_item(self, newave_mini_deck: Path) -> None:
        result = run_preflight(newave_mini_deck)

        assert result.verdict is PreflightVerdict.OK
        assert self._LABEL not in [c.label for c in result.checks]

    def test_a_file_switched_off_in_dger_is_not_checked(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(newave_mini_deck, tmp_path, (1, "EXPORTACAO ARG", "10."))
        write_flag(deck / "dger.dat", "CONS. CARGA ADICIONAL", 21, 0)

        result = run_preflight(deck)

        assert result.verdict is PreflightVerdict.OK
        assert "dger-switch-off" in [d.code for d in result.diagnostics]
        assert self._LABEL not in [c.label for c in result.checks]

    def test_an_unreadable_file_is_warned_as_convert_warns(
        self,
        newave_mini_deck: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def boom(_path: Path) -> None:
            raise ValueError("bad record")

        monkeypatch.setattr(
            "novomodelo_bridge.newave.converters.stochastic.parse_cadical", boom
        )
        deck = self._deck(newave_mini_deck, tmp_path, (1, "ANDE", "10."))

        result = run_preflight(deck)

        assert [
            d.code for d in result.diagnostics if d.severity is Severity.WARNING
        ] == ["c-adic-unreadable"]
        assert result.verdict is PreflightVerdict.WARNINGS
        assert all(check.passed for check in result.checks)

    def test_study_months_above_the_deck_skips_the_check(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = self._deck(newave_mini_deck, tmp_path, (1, "EXPORTACAO ARG", "10."))

        result = run_preflight(deck, study_months=54)

        assert result.verdict is PreflightVerdict.WILL_NOT_CONVERT
        assert self._LABEL not in [c.label for c in result.checks]
