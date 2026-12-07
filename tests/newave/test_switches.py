"""The ``dger.dat`` switch table (``novomodelo_bridge.newave.switches``)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock

import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.newave.switches import (
    SWITCH_OFF_CODE,
    DgerSwitches,
    PostStudyFlags,
    switch_off_diagnostic,
    switched_off_inputs,
)
from tests.conftest import make_nw_files

if TYPE_CHECKING:
    from inewave.newave import Dger

_PLAIN = {
    "agrint": "agrupamento_livre",
    "c_adic": "considera_carga_adicional",
    "canal_desvio": "canal_desvio",
    "ghmin": "considera_ghmin",
    "max_outflow": "restricao_defluencia",
    "re_dat": "restricoes_eletricas",
    "restricao_eletrica": "restricoes_eletricas_especiais",
}
_POST_STUDY = {
    "cfuga_cmont": "sazonaliza_cfuga_cmont",
    "vmaxt": "sazonaliza_vmaxt",
    "vmint": "sazonaliza_vmint",
    "gtmin_gtmax": "sazonaliza_gtmin_gtmax",
}
_ALL_OFF = dict.fromkeys(_POST_STUDY, False)


def _dger(**values: object) -> MagicMock:
    """A dger double whose unset switch lines read as absent (``None``)."""
    dger = MagicMock()
    for field in (
        *_PLAIN.values(),
        "desconsidera_vazao_minima",
        "restricao_turbinamento",
        "restricoes_rhq",
    ):
        setattr(dger, field, None)
    for field, value in values.items():
        setattr(dger, field, value)
    return dger


def _lines(**values: object) -> Dger:
    """A dger carrying only the given lines, as inewave reads a sparse deck."""
    return cast("Dger", SimpleNamespace(**values))


class TestFromDger:
    def test_absent_lines_count_as_on(self) -> None:
        switches = DgerSwitches.from_dger(_dger())
        plain = (name for name in _PLAIN if name != "max_outflow")
        for name in (*plain, "min_outflow", "turbined_max", "turbined_min"):
            switch = getattr(switches, name)
            assert switch.on, name
            assert switch.value is None

    @pytest.mark.parametrize("dger", [_dger(), MagicMock()], ids=["absent", "double"])
    def test_a_missing_max_outflow_value_reads_as_zero_and_off(
        self, dger: MagicMock
    ) -> None:
        """NEWAVE reads a missing REST. DEFL. MAXIMA as 0, which is off."""
        switches = DgerSwitches.from_dger(dger)
        assert switches.max_outflow.value == 0
        assert switches.max_outflow.on is False
        assert switches.ghmin.on

    def test_a_test_double_attribute_counts_as_absent(self) -> None:
        """A MagicMock attribute is not a number, so it reads as an absent line."""
        assert DgerSwitches.from_dger(MagicMock()).ghmin.on

    @pytest.mark.parametrize("name", sorted(_PLAIN))
    def test_plain_switch_off_at_zero_on_otherwise(self, name: str) -> None:
        field = _PLAIN[name]
        assert not getattr(DgerSwitches.from_dger(_dger(**{field: 0})), name).on
        assert getattr(DgerSwitches.from_dger(_dger(**{field: 1})), name).on
        assert getattr(DgerSwitches.from_dger(_dger(**{field: 2})), name).on

    @pytest.mark.parametrize(
        ("dger", "on"),
        [
            (_dger(restricoes_rhq=1), True),
            (_dger(restricoes_rhq=0), False),
            (_dger(), False),
            (MagicMock(), False),
        ],
        ids=["one", "zero", "absent", "double"],
    )
    def test_restricao_vazao_switch_reads_a_missing_value_as_zero(
        self, dger: MagicMock, on: bool
    ) -> None:
        switch = DgerSwitches.from_dger(dger).restricao_vazao
        assert switch.on is on
        assert switch.label == "REST.HID. VAZAO(RHQ)"
        assert switch.ignored == "restricao-vazao.csv"

    def test_min_outflow_switch_is_inverted(self) -> None:
        assert DgerSwitches.from_dger(_dger(desconsidera_vazao_minima=0)).min_outflow.on
        off = DgerSwitches.from_dger(_dger(desconsidera_vazao_minima=1)).min_outflow
        assert not off.on
        assert off.label == "DESCONSIDERA VAZMIN"
        assert off.value == 1

    @pytest.mark.parametrize(
        ("value", "max_on", "min_on"),
        [(0, False, False), (1, True, True), (2, True, False), (3, False, True)],
    )
    def test_turbining_switch_selects_directions(
        self, value: int, max_on: bool, min_on: bool
    ) -> None:
        switches = DgerSwitches.from_dger(_dger(restricao_turbinamento=value))
        assert switches.turbined_max.on is max_on
        assert switches.turbined_min.on is min_on
        assert switches.turbined_max.ignored != switches.turbined_min.ignored


class TestPostStudyFlags:
    @pytest.mark.parametrize("field", sorted(_POST_STUDY))
    def test_only_a_one_turns_a_flag_on(self, field: str) -> None:
        line = _POST_STUDY[field]
        on = PostStudyFlags.from_dger(_lines(**{line: 1}))
        assert asdict(on) == {**_ALL_OFF, field: True}
        for other in (0, 2):
            off = PostStudyFlags.from_dger(_lines(**{line: other}))
            assert asdict(off) == _ALL_OFF

    @pytest.mark.parametrize(
        "dger",
        [_lines(), _lines(**dict.fromkeys(_POST_STUDY.values()))],
        ids=["no-attribute", "none"],
    )
    def test_an_absent_line_counts_as_off(self, dger: Dger) -> None:
        assert asdict(PostStudyFlags.from_dger(dger)) == _ALL_OFF

    def test_a_test_double_attribute_counts_as_off(self) -> None:
        assert asdict(PostStudyFlags.from_dger(MagicMock())) == _ALL_OFF


class TestSwitchOffDiagnostic:
    def test_is_info_and_names_the_switch_and_the_input(self) -> None:
        switch = DgerSwitches.from_dger(_dger(considera_ghmin=0)).ghmin
        diag = switch_off_diagnostic(switch)
        assert diag.code == SWITCH_OFF_CODE
        assert diag.severity is Severity.INFO
        assert "ghmin.dat" in diag.title
        assert "CONSIDERA GHMIN = 0" in diag.title
        assert diag.notes == []
        assert diag.remediation is None
        assert diag.table is None

    @pytest.mark.parametrize(
        "plants", [[(5, "FURNAS")], [(7, "ITUMBIARA"), (5, "FURNAS")]]
    )
    def test_plants_become_a_code_name_table_and_a_count_in_the_title(
        self, plants: list[tuple[int, str]]
    ) -> None:
        switch = DgerSwitches.from_dger(_dger(restricao_defluencia=0)).max_outflow
        bare = switch_off_diagnostic(switch)
        diag = switch_off_diagnostic(switch, plants)
        assert diag.severity is Severity.INFO
        assert diag.table is not None
        assert diag.table.columns == ["Code", "Name"]
        assert diag.table.rows == [list(plant) for plant in plants]
        assert diag.title == f"{bare.title} ({len(plants)})"
        assert diag.summary == bare.summary


class TestSwitchedOffInputs:
    def test_reports_only_present_inputs_whose_switch_is_off(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(
            tmp_path, ghmin=tmp_path / "ghmin.dat", modif=tmp_path / "modif.dat"
        )
        switches = DgerSwitches.from_dger(
            _dger(
                considera_ghmin=0,
                agrupamento_livre=0,  # agrint.dat absent: not reported
                restricao_turbinamento=3,  # modif present: TURBMAXT reported
                restricao_defluencia=1,  # VAZMAXT considered: not reported
                canal_desvio=0,  # modif present, CDESVIO unknown: not reported
                restricoes_eletricas_especiais=0,  # csv absent: not reported
            )
        )
        off = switched_off_inputs(files, switches)
        assert [s.ignored for s in off] == [
            "ghmin.dat",
            "TURBMAXT records of modif.dat",
        ]

    def test_min_outflow_needs_no_file_and_csv_presence_comes_from_the_index(
        self, tmp_path: Path
    ) -> None:
        files = make_nw_files(
            tmp_path, restricao_eletrica=tmp_path / "restricao-eletrica.csv"
        )
        switches = DgerSwitches.from_dger(
            _dger(desconsidera_vazao_minima=1, restricoes_eletricas_especiais=0)
        )
        off = switched_off_inputs(files, switches)
        assert [s.ignored for s in off] == [
            "restricao-eletrica.csv",
            "minimum outflow (VAZMIN, VAZMINT)",
        ]

    @pytest.mark.parametrize("value", [0, None], ids=["zero", "missing"])
    def test_restricao_vazao_is_reported_only_when_the_index_lists_its_file(
        self, tmp_path: Path, value: int | None
    ) -> None:
        switches = DgerSwitches.from_dger(_dger(restricoes_rhq=value))
        with_file = make_nw_files(
            tmp_path, restricao_vazao=tmp_path / "restricao-vazao.csv"
        )
        assert switched_off_inputs(with_file, switches) == [switches.restricao_vazao]
        assert switched_off_inputs(make_nw_files(tmp_path), switches) == []

    @pytest.mark.parametrize("value", [0, None], ids=["zero", "missing"])
    def test_max_outflow_is_reported_only_when_modif_is_present(
        self, tmp_path: Path, value: int | None
    ) -> None:
        switches = DgerSwitches.from_dger(_dger(restricao_defluencia=value))
        with_modif = make_nw_files(tmp_path, modif=tmp_path / "modif.dat")
        assert switched_off_inputs(with_modif, switches) == [switches.max_outflow]
        assert switched_off_inputs(make_nw_files(tmp_path), switches) == []


# ---------------------------------------------------------------------------
# Pumping station (bombeamento) switch
# ---------------------------------------------------------------------------


class TestBombeamentoSwitch:
    def test_bombeamento_switch_uses_plain_pattern(self) -> None:
        """bombeamento switch follows plain() pattern: off at 0, on otherwise."""
        switches_on = DgerSwitches.from_dger(_dger(estacoes_bombeamento=1))
        switches_off = DgerSwitches.from_dger(_dger(estacoes_bombeamento=0))
        switches_absent = DgerSwitches.from_dger(_dger())

        assert switches_on.bombeamento.on is True
        assert switches_off.bombeamento.on is False
        assert switches_absent.bombeamento.on is True  # absent = on

    def test_bombeamento_switch_label_and_ignored(self) -> None:
        """bombeamento switch has correct label and ignored description."""
        switches = DgerSwitches.from_dger(_dger(estacoes_bombeamento=1))

        assert switches.bombeamento.label == "ESTACOES BOMBEAMENTO"
        assert switches.bombeamento.ignored == "pumping stations"

    def test_bombeamento_in_switched_off_inputs(self, tmp_path: Path) -> None:
        """bombeamento appears in switched_off_inputs when file present and switch off."""
        files = make_nw_files(
            tmp_path, estacao_bombeamento=tmp_path / "estacao-bombeamento.csv"
        )
        switches = DgerSwitches.from_dger(_dger(estacoes_bombeamento=0))

        off = switched_off_inputs(files, switches)

        ignored_names = [s.ignored for s in off]
        assert "pumping stations" in ignored_names

    def test_bombeamento_not_in_switched_off_when_file_absent(
        self, tmp_path: Path
    ) -> None:
        """bombeamento not reported when file is absent, even if switch is off."""
        files = make_nw_files(tmp_path)  # No pumping file
        switches = DgerSwitches.from_dger(_dger(estacoes_bombeamento=0))

        off = switched_off_inputs(files, switches)

        ignored_names = [s.ignored for s in off]
        assert "pumping stations" not in ignored_names
