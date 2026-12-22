"""Exit-code and ``--json`` envelope contract, asserted across every command.

``.claude/rules/bridge.md`` (section 6) and the README promise that, under
``--json``, every failure prints exactly one verdict envelope on stdout and that
an error status and a non-zero exit code travel together. These tests hold the
twin tracks to the same codes for the same failure (a missing source exits the
same on NEWAVE and DECOMP) and hold every command, found by walking the real
command tree, to the usage-error contract. Tier-1: nothing needs ``novomodelo``.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import typer.main
from typer.core import TyperGroup
from typer.testing import CliRunner

from novomodelo_bridge.cli import app
from tests.conftest import (
    write_hydro_coded_1004_copy,
    write_stage_level_findings_copy,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ENVELOPE_KEYS = ["schema_version", "command", "status", "summary", "diagnostics"]


def _run(argv: list[str]) -> Any:
    return CliRunner().invoke(app, argv)


def _envelope(result: Any) -> dict[str, Any]:
    """Stdout must be one JSON document with exactly the five envelope keys."""
    document = json.loads(result.stdout)
    assert list(document) == ENVELOPE_KEYS
    return document


def _errors(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [d for d in document["diagnostics"] if d["severity"] == "error"]


def _leaf_commands() -> Iterator[list[str]]:
    def walk(command: Any, path: list[str]) -> Iterator[list[str]]:
        if isinstance(command, TyperGroup):
            for name, child in command.commands.items():
                yield from walk(child, [*path, name])
        else:
            yield path

    yield from walk(typer.main.get_command(app), [])


LEAF_COMMANDS = sorted(_leaf_commands())


@pytest.fixture
def missing(tmp_path: Path) -> Path:
    return tmp_path / "does-not-exist"


@pytest.fixture
def empty(tmp_path: Path) -> Path:
    directory = tmp_path / "empty"
    directory.mkdir()
    return directory


class TestUsageErrors:
    @pytest.mark.parametrize("path", LEAF_COMMANDS, ids=" ".join)
    def test_every_command_envelopes_a_usage_error_under_json(
        self, path: list[str]
    ) -> None:
        result = _run([*path, "--no-such-option", "--json"])

        assert result.exit_code == 2
        document = _envelope(result)
        assert document["command"] == " ".join(path)
        assert document["status"] == "error"
        assert document["summary"] == {}
        (diagnostic,) = document["diagnostics"]
        assert diagnostic["code"] == "usage-error"
        assert diagnostic["severity"] == "error"
        assert "--no-such-option" in diagnostic["summary"]
        assert result.stderr == ""

    @pytest.mark.parametrize("path", LEAF_COMMANDS, ids=" ".join)
    def test_every_command_leaves_a_usage_error_to_click_without_json(
        self, path: list[str], dumb_terminal: None
    ) -> None:
        result = _run([*path, "--no-such-option"])

        assert result.exit_code == 2
        assert result.stdout == ""
        assert "--no-such-option" in result.stderr

    @pytest.mark.parametrize(
        ("argv", "command", "fragment"),
        [
            (["convert", "newave", "--json"], "convert newave", "Missing argument"),
            (["convert", "decomp", "--json"], "convert decomp", "Missing argument"),
            (["compare", "newave", "--json"], "compare newave", "Missing argument"),
            (["compare", "decomp", "--json"], "compare decomp", "Missing argument"),
            (["check", "newave", "--json"], "check newave", "Missing argument"),
            (["check", "decomp", "--json"], "check decomp", "Missing argument"),
            (["dashboard", "--json"], "dashboard", "Missing argument"),
            (["export", "dessem", "--json"], "export dessem", "Missing argument"),
            (["convert", "bogus", "--json"], "convert", "No such command"),
            (["bogus", "--json"], "novomodelo-bridge", "No such command"),
            (["--bogus", "convert", "--json"], "novomodelo-bridge", "No such option"),
        ],
        ids=lambda value: value if isinstance(value, str) else " ".join(value),
    )
    def test_the_command_names_where_the_command_line_was_rejected(
        self, argv: list[str], command: str, fragment: str
    ) -> None:
        result = _run(argv)

        assert result.exit_code == 2
        document = _envelope(result)
        assert document["command"] == command
        assert fragment in document["diagnostics"][0]["summary"]

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_an_invalid_option_value_is_a_usage_error_on_both_tracks(
        self, track: str, missing: Path, empty: Path
    ) -> None:
        result = _run(
            ["compare", track, str(missing), str(empty), "--tolerance", "abc", "--json"]
        )

        assert result.exit_code == 2
        document = _envelope(result)
        assert document["command"] == f"compare {track}"
        assert document["diagnostics"][0]["code"] == "usage-error"

    def test_help_is_not_a_failure_under_json(self) -> None:
        result = _run(["convert", "newave", "--help", "--json"])

        assert result.exit_code == 0
        assert "Usage" in result.stdout

    def test_version_is_not_a_failure(self) -> None:
        assert _run(["--version"]).exit_code == 0


class TestTwinTrackParity:
    """The same failure exits the same way on NEWAVE and DECOMP."""

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_convert_missing_source_exits_one(
        self, track: str, missing: Path, tmp_path: Path
    ) -> None:
        result = _run(["convert", track, str(missing), str(tmp_path / "out"), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert (document["command"], document["status"]) == (
            f"convert {track}",
            "error",
        )

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_compare_missing_source_exits_one(
        self, track: str, missing: Path, empty: Path
    ) -> None:
        result = _run(["compare", track, str(missing), str(empty), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert (document["command"], document["status"]) == (
            f"compare {track}",
            "error",
        )

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_compare_source_without_a_deck_exits_one(
        self, track: str, empty: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "output"
        output.mkdir()

        result = _run(["compare", track, str(empty), str(output), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert document["status"] == "error"
        assert document["diagnostics"][0]["code"] == "source-file-missing"

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_check_missing_source_exits_two_will_not_convert(
        self, track: str, missing: Path
    ) -> None:
        result = _run(["check", track, str(missing), "--json"])

        assert result.exit_code == 2
        document = _envelope(result)
        assert (document["command"], document["status"]) == (
            f"check {track}",
            "will-not-convert",
        )

    def test_check_newave_refuses_a_deficit_curve_with_the_convert_code(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(newave_mini_deck, deck)
        sistema = deck / "sistema.dat"
        lines = sistema.read_text(encoding="latin-1").splitlines(keepends=True)
        # A declared count of 3 leaves tier 3, priced 0000.00, unpriced.
        lines[lines.index(" NUMERO DE PATAMARES DE DEFICIT\n") + 2] = "   3\n"
        sistema.write_text("".join(lines), encoding="latin-1")

        check = _run(["check", "newave", str(deck), "--json"])
        convert = _run(
            ["convert", "newave", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        document = _envelope(check)
        assert document["status"] == "will-not-convert"
        [check_error] = _errors(document)
        [convert_error] = _errors(_envelope(convert))
        assert check_error["code"] == convert_error["code"] == "source-field-parse"

    def test_check_and_convert_newave_refuse_an_unreadable_submarket_code_alike(
        self, newave_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(newave_mini_deck, deck)
        sistema = deck / "sistema.dat"
        lines = sistema.read_text(encoding="latin-1").splitlines(keepends=True)
        [row] = [i for i, line in enumerate(lines) if line.startswith(" 2   SUL")]
        lines[row] = "ab" + lines[row][2:]
        sistema.write_text("".join(lines), encoding="latin-1")

        check = _run(["check", "newave", str(deck), "--json"])
        convert = _run(
            ["convert", "newave", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        check_document = _envelope(check)
        assert check_document["status"] == "will-not-convert"
        assert convert.exit_code == 1
        convert_document = _envelope(convert)
        assert convert_document["status"] == "error"
        [check_error] = _errors(check_document)
        [convert_error] = _errors(convert_document)
        assert check_error["code"] == convert_error["code"] == "source-field-parse"
        assert "no readable code" in check_error["summary"]
        assert check_error["summary"] == convert_error["summary"]

    def test_check_and_convert_newave_refuse_a_hydro_coded_1000_or_above_alike(
        self, tmp_path: Path
    ) -> None:
        deck = write_hydro_coded_1004_copy(tmp_path / "deck")

        check = _run(["check", "newave", str(deck), "--json"])
        convert = _run(
            ["convert", "newave", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        check_document = _envelope(check)
        assert (check_document["command"], check_document["status"]) == (
            "check newave",
            "will-not-convert",
        )
        assert convert.exit_code == 1
        convert_document = _envelope(convert)
        assert convert_document["status"] == "error"
        [check_error] = _errors(check_document)
        [convert_error] = _errors(convert_document)
        assert check_error["code"] == convert_error["code"] == "source-unsupported"
        assert "[1004]" in check_error["summary"]
        assert check_error["summary"] == convert_error["summary"]

    def test_check_and_convert_decomp_refuse_a_subsystem_coded_6_alike(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        text = dadger.read_text(encoding="latin-1")
        record = "SB  11   FC"
        assert text.count(record) == 1
        dadger.write_text(text.replace(record, "SB   6   FC"), encoding="latin-1")

        check = _run(["check", "decomp", str(deck), "--json"])
        convert = _run(
            ["convert", "decomp", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        check_document = _envelope(check)
        assert (check_document["command"], check_document["status"]) == (
            "check decomp",
            "will-not-convert",
        )
        assert convert.exit_code == 1
        convert_document = _envelope(convert)
        assert convert_document["status"] == "error"
        [check_error] = _errors(check_document)
        [convert_error] = _errors(convert_document)
        assert check_error["code"] == convert_error["code"] == "source-unsupported"
        assert "subsystem 6" in check_error["summary"]
        assert check_error["summary"] == convert_error["summary"]

    def test_check_and_convert_decomp_refuse_a_non_increasing_deficit_cost_alike(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        text = dadger.read_text(encoding="latin-1")
        record = (
            "CD   2    1   2PDEF      1     100   8291.25  100   8291.25  100   8291.25"
        )
        assert text.count(record) == 1
        flat = record.replace("8291.25", "4000.00")
        dadger.write_text(text.replace(record, flat), encoding="latin-1")

        check = _run(["check", "decomp", str(deck), "--json"])
        convert = _run(
            ["convert", "decomp", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        check_document = _envelope(check)
        assert check_document["status"] == "will-not-convert"
        assert convert.exit_code == 1
        convert_document = _envelope(convert)
        assert convert_document["status"] == "error"
        [check_error] = _errors(check_document)
        [convert_error] = _errors(convert_document)
        assert check_error["code"] == convert_error["code"] == "source-field-parse"
        assert "not above the 4145.63 of curve 1" in check_error["summary"]
        assert check_error["summary"] == convert_error["summary"]

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_compare_unreadable_novomodelo_output_exits_two(
        self,
        track: str,
        newave_mini_run: Path,
        decomp_mini_run: Path,
        empty: Path,
    ) -> None:
        deck = {"newave": newave_mini_run, "decomp": decomp_mini_run}[track]

        result = _run(["compare", track, str(deck), str(empty), "--json"])

        assert result.exit_code == 2
        document = _envelope(result)
        assert (document["command"], document["status"]) == (
            f"compare {track}",
            "error",
        )

    def test_the_tracks_report_the_same_code_for_the_same_failure(
        self, missing: Path, empty: Path
    ) -> None:
        def outcome(track: str) -> tuple[int, str, str]:
            result = _run(["compare", track, str(missing), str(empty), "--json"])
            document = _envelope(result)
            return (
                result.exit_code,
                document["status"],
                document["diagnostics"][0]["code"],
            )

        assert outcome("newave") == outcome("decomp")


_AC_LEVEL_SEVERITIES = {
    "decomp-ac-level-out-of-order": "warning",
    "decomp-ac-cotvol-not-followed": "warning",
    "decomp-ac-cotvol-fixed-level": "info",
    "decomp-ac-cotvol-held-levels": "info",
    "decomp-ac-curve-extended": "info",
}


class TestCheckDecompDeckFindings:
    """The deck-only findings ``convert decomp`` reports set the ``check decomp``
    exit code and ``--json`` status."""

    def test_check_decomp_reports_each_ac_level_finding_at_its_severity(
        self, tmp_path: Path
    ) -> None:
        deck = write_stage_level_findings_copy(tmp_path / "deck")

        result = _run(["check", "decomp", str(deck), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert document["status"] == "warnings"
        severities = {d["code"]: d["severity"] for d in document["diagnostics"]}
        assert _AC_LEVEL_SEVERITIES.items() <= severities.items()
        assert "decomp-ac-cotvol-outside-curve" not in severities

    def test_check_decomp_notes_the_extended_curve_without_a_warning(
        self, decomp_mini_deck: Path
    ) -> None:
        result = _run(["check", "decomp", str(decomp_mini_deck), "--json"])

        document = _envelope(result)
        severities = {d["code"]: d["severity"] for d in document["diagnostics"]}
        assert severities["decomp-ac-curve-extended"] == "info"
        assert [
            code
            for code, severity in severities.items()
            if code.startswith("decomp-ac-") and severity == "warning"
        ] == []

    def test_check_decomp_warns_on_an_ac_level_apart_from_cotvol(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        text = dadger.read_bytes().decode("latin-1")
        for register in ("VOLMIN", "VOLMAX"):
            record = f"AC  135  {register}         95.37"
            assert text.count(record) == 1
            text = text.replace(record, record.replace("95.37", "95.00"))
        dadger.write_bytes(text.encode("latin-1"))

        result = _run(["check", "decomp", str(deck), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        severities = {d["code"]: d["severity"] for d in document["diagnostics"]}
        assert severities["decomp-ac-cotvol-level-conference"] == "warning"

    def test_check_and_convert_decomp_refuse_an_ac_level_past_the_prolonged_polynomial_alike(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        lines = dadger.read_bytes().decode("latin-1").splitlines(keepends=True)
        [anchor] = [
            i
            for i, line in enumerate(lines)
            if line.startswith("AC  285  COTVOL        5")
            and line.rstrip().endswith("ABR  1 2026")
        ]
        eol = "\r\n" if lines[anchor].endswith("\r\n") else "\n"
        lines[anchor + 1 : anchor + 1] = [
            f"AC  285  {register}{20000.0:>14.2f}{'':40}MAR  2 2026{eol}"
            for register in ("VOLMIN", "VOLMAX")
        ]
        dadger.write_bytes("".join(lines).encode("latin-1"))

        check = _run(["check", "decomp", str(deck), "--json"])
        convert = _run(
            ["convert", "decomp", str(deck), str(tmp_path / "out"), "--json"]
        )

        assert check.exit_code == 2
        check_document = _envelope(check)
        assert check_document["status"] == "will-not-convert"
        assert convert.exit_code == 1
        convert_document = _envelope(convert)
        assert convert_document["status"] == "error"
        [check_error] = _errors(check_document)
        [convert_error] = _errors(convert_document)
        assert check_error["code"] == convert_error["code"] == "source-field-parse"
        assert check_error["summary"].startswith(
            "hidr.dat: the volume-cota polynomial of plant 285 (JIRAU) is "
            "prolonged above its maximum volume"
        )
        assert check_error["summary"] == convert_error["summary"]

    def test_check_decomp_exits_two_when_a_stage_volume_cannot_be_resolved(
        self, decomp_mini_deck: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.decomp.converters.cadastro.stage_volume.plant_stage_volumes",
            MagicMock(side_effect=ValueError("plant 285, stage 3: boom")),
        )

        result = _run(["check", "decomp", str(decomp_mini_deck), "--json"])

        assert result.exit_code == 2
        document = _envelope(result)
        assert document["status"] == "will-not-convert"
        assert [error["summary"] for error in _errors(document)] == [
            "plant 285, stage 3: boom"
        ]


class TestOtherFamilies:
    def test_dashboard_missing_case_exits_one(self, missing: Path) -> None:
        result = _run(["dashboard", str(missing), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert (document["command"], document["status"]) == ("dashboard", "error")

    def test_export_dessem_missing_deck_exits_one(
        self, missing: Path, empty: Path
    ) -> None:
        result = _run(["export", "dessem", str(missing), str(empty), "--json"])

        assert result.exit_code == 1
        document = _envelope(result)
        assert (document["command"], document["status"]) == ("export dessem", "error")

    def test_export_dessem_missing_case_exits_one(
        self, decomp_mini_deck: Path, missing: Path
    ) -> None:
        result = _run(
            ["export", "dessem", str(decomp_mini_deck), str(missing), "--json"]
        )

        assert result.exit_code == 1
        document = _envelope(result)
        assert (document["command"], document["status"]) == ("export dessem", "error")
