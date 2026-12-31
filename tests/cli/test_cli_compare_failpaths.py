"""``compare`` early-exit fail-paths routed through ``_fail``.

Covers the compare failures ``_load_compare_context`` (source-model case
missing or refused, exit 1), ``_resolve_compare_formats`` (bad ``--format``, exit 2), the
two compare handlers' read-error ``except`` blocks (exit 2; ``compare
decomp`` exits 1 on a source-side failure) and both handlers' refusal of a
case converted from another deck, or of a run output written from an earlier
conversion of the case (exit 2). Each emits a valid ``--json``
error envelope on stdout instead of staying empty/stderr-only, and a plain
run still renders the diagnostic to stderr. All of them fail before any
primary result is printed, so their
plain-mode stdout is empty; a bad ``--format`` fails before the comparison
runs at all. Also covers the diagnostics the HTML report emits while it is
built, which must reach the run's notes, ``comparison.json`` manifest and
``--json`` envelope. Tier-1: no ``novomodelo`` import at module scope; all inputs are
synthetic/mocked, never a gitignored ``example/`` deck.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from novomodelo_bridge.novomodelo.case_io import CONVERSION_MANIFEST_FILE
from tests.conftest import (
    DECOMP_MINI_DECK,
    NEWAVE_MINI_DECK,
    empty_alignment,
    finished_run,
    finished_run_copy,
    make_nw_files,
)
from tests.novomodelo_output_builders import (
    write_minimal_hydros_json,
    write_sim_entity_partition,
)

if TYPE_CHECKING:
    from novomodelo_bridge.comparators.dataset import ComparisonDataset

_LOG = logging.getLogger(__name__)


def _invoke_main(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[int, str, str]:
    """Run the CLI in-process with ``sys.argv``/stdout/stderr captured."""
    from novomodelo_bridge import cli

    monkeypatch.setattr(sys, "argv", ["novomodelo-bridge", *argv])

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    exit_code = 0

    with patch("sys.stdout", stdout_buf), patch("sys.stderr", stderr_buf):
        try:
            cli.main()
        except SystemExit as exc:
            exit_code = int(exc.code) if exc.code is not None else 0

    return exit_code, stdout_buf.getvalue(), stderr_buf.getvalue()


def _patch_compare_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the shared NEWAVE case/alignment loaders."""
    # ``.files`` must be a real ``NewaveFiles`` dataclass (not a further
    # MagicMock attribute) — ``hash_input_files`` reflects over it via
    # ``dataclasses.fields``, which raises on a non-dataclass. The paths
    # need not exist: a missing file degrades to a ``None`` hash/size.
    monkeypatch.setattr(
        "novomodelo_bridge.newave.case.NewaveCase.from_directory",
        classmethod(
            lambda cls, _dir: MagicMock(
                id_map=MagicMock(), files=make_nw_files(Path("nw"))
            )
        ),
    )
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.newave.alignment.align_case_entities",
        lambda *_a: empty_alignment(),
    )


def _patch_decomp_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.align_case_entities",
        lambda *_a: empty_alignment(),
    )


def _fake_results_dataset() -> ComparisonDataset:
    """A one-row within-tol dataset built through the shared assembly kernel."""
    from novomodelo_bridge.comparators.analyze import build_results_dataset
    from novomodelo_bridge.comparators.model import PercentileData, ResultComparison

    results = [
        ResultComparison(
            entity_type="hydro",
            entity_name="ITAIPU",
            newave_code=10,
            novomodelo_id=0,
            stage=0,
            variable="generation_mw",
            newave_value=100.0,
            novomodelo_value=100.0,
            abs_diff=0.0,
            rel_diff=0.0,
        ),
    ]
    return build_results_dataset(results, PercentileData(), 1e-2)


def _fake_decomp_dataset() -> ComparisonDataset:
    """:func:`_fake_results_dataset` plus the ``unmapped`` metadata the DECOMP
    summary reads."""
    dataset = _fake_results_dataset()
    dataset.metadata["unmapped"] = []
    return dataset


def _write_run_hydros(output_dir: Path, hydro_ids: list[int]) -> None:
    """Write a one-stage ``simulation/hydros`` partition holding *hydro_ids*."""
    write_sim_entity_partition(
        output_dir,
        "hydros",
        0,
        [{"stage_id": 0, "hydro_id": hydro_id} for hydro_id in hydro_ids],
    )


def _case_hydro_ids(output_dir: Path) -> list[int]:
    hydros_path = output_dir.parent / "system" / "hydros.json"
    return [
        h["id"] for h in json.loads(hydros_path.read_text(encoding="utf-8"))["hydros"]
    ]


def _edit_case_hydros(output_dir: Path, edit: Any) -> None:
    """Apply *edit* to the ``hydros`` list of the case ``system/hydros.json``."""
    hydros_path = output_dir.parent / "system" / "hydros.json"
    document = json.loads(hydros_path.read_text(encoding="utf-8"))
    edit(document["hydros"])
    hydros_path.write_text(json.dumps(document), encoding="utf-8")


def _table_rows(document: dict[str, Any], code: str) -> list[list[Any]]:
    [diagnostic] = [d for d in document["diagnostics"] if d["code"] == code]
    return diagnostic["table"]["rows"]


def _assert_refused_as_an_earlier_conversion(document: dict[str, Any]) -> None:
    assert document["status"] == "error"
    [diagnostic] = [
        d for d in document["diagnostics"] if d["code"] == "case-deck-mismatch"
    ]
    assert "1 hydro id the case does not hold: [0]" in diagnostic["summary"]
    assert "run novomodelo on the case again" in diagnostic["summary"]


def _assert_refused_as_numbered_by_position(document: dict[str, Any]) -> None:
    assert document["status"] == "error"
    [diagnostic] = [
        d for d in document["diagnostics"] if d["code"] == "case-numbered-by-position"
    ]
    assert "Convert the deck again" in diagnostic["remediation"]


def _record_bridge_version(output_dir: Path, version: str) -> None:
    (output_dir.parent / CONVERSION_MANIFEST_FILE).write_text(
        json.dumps({"bridge_version": version}), encoding="utf-8"
    )


class TestCompareNewaveMissingSourceCase:
    """``_load_compare_context``'s ``FileNotFoundError`` -> ``_fail(..., 1)``."""

    @staticmethod
    def _raise_missing(cls: object, _dir: Path) -> object:
        raise FileNotFoundError("caso.dat not found")

    def test_json_emits_error_envelope_exit_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.newave.case.NewaveCase.from_directory",
            classmethod(self._raise_missing),
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, stdout, stderr = _invoke_main(
            ["compare", "newave", str(tmp_path / "nw"), str(novomodelo_dir), "--json"],
            monkeypatch,
        )

        assert code == 1
        document = json.loads(stdout)
        assert document["command"] == "compare newave"
        assert document["status"] == "error"
        assert document["summary"] == {}
        assert "caso.dat not found" in document["diagnostics"][0]["summary"]
        assert stderr == ""

    def test_plain_empty_stdout_stderr_diagnostic_exit_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.newave.case.NewaveCase.from_directory",
            classmethod(self._raise_missing),
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, stdout, stderr = _invoke_main(
            ["compare", "newave", str(tmp_path / "nw"), str(novomodelo_dir)],
            monkeypatch,
        )

        assert code == 1
        assert stdout == ""
        assert "caso.dat not found" in stderr


class TestCompareNewaveRefusedSourceCase:
    """A ``BridgeError`` from the source-side reads -> ``_fail(..., 1)``."""

    @staticmethod
    def _refused_deck_and_empty_output(
        newave_mini_deck: Path, tmp_path: Path
    ) -> tuple[Path, Path]:
        deck = finished_run_copy(newave_mini_deck, tmp_path / "nw", "newave")
        sistema = deck / "sistema.dat"
        text = sistema.read_text(encoding="latin-1")
        assert text.count(" 2   SUL ") == 1
        sistema.write_text(text.replace(" 2   SUL ", " ab  SUL "), encoding="latin-1")
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()
        return deck, novomodelo_dir

    def test_json_emits_error_envelope_exit_1(
        self, newave_mini_deck: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deck, novomodelo_dir = self._refused_deck_and_empty_output(
            newave_mini_deck, tmp_path
        )

        code, stdout, stderr = _invoke_main(
            ["compare", "newave", str(deck), str(novomodelo_dir), "--json"],
            monkeypatch,
        )

        assert code == 1
        document = json.loads(stdout)
        assert document["command"] == "compare newave"
        assert document["status"] == "error"
        assert document["diagnostics"][0]["code"] == "source-field-parse"
        assert stderr == ""

    def test_plain_empty_stdout_stderr_diagnostic_exit_1(
        self, newave_mini_deck: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deck, novomodelo_dir = self._refused_deck_and_empty_output(
            newave_mini_deck, tmp_path
        )

        code, stdout, stderr = _invoke_main(
            ["compare", "newave", str(deck), str(novomodelo_dir)], monkeypatch
        )

        assert code == 1
        assert stdout == ""
        assert "sistema.dat" in stderr


class TestCompareNewaveRefusedDeck:
    """A deck the conversion refuses stops ``compare newave`` with exit 1."""

    @staticmethod
    def _refuse(*_args: object, **_kwargs: object) -> object:
        from novomodelo_bridge.core.errors import UnsupportedSourceError

        raise UnsupportedSourceError(
            "hydro plants coded 1000 or above are not converted yet: [1000]",
            path="confhd.dat",
            field="codigo_usina",
        )

    def test_json_emits_error_envelope_exit_1(
        self, newave_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.newave.id_map.build_id_map_from_readers", self._refuse
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        code, stdout, _ = _invoke_main(
            ["compare", "newave", str(newave_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 1
        document = json.loads(stdout)
        assert document["command"] == "compare newave"
        assert document["status"] == "error"
        [diagnostic] = [d for d in document["diagnostics"] if d["severity"] == "error"]
        assert diagnostic["code"] == "source-unsupported"
        assert "[1000]" in diagnostic["summary"]


def _never_compared(**_kwargs: object) -> object:
    raise AssertionError("the comparison ran despite a bad --format")


class TestCompareNewaveBadFormat:
    """``_resolve_compare_formats``'s ``ValueError`` -> ``_fail(..., 2)``."""

    def test_json_emits_error_envelope_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_compare_context(monkeypatch)
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            _never_compared,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, stdout, stderr = _invoke_main(
            [
                "compare",
                "newave",
                str(tmp_path / "nw"),
                str(novomodelo_dir),
                "--format",
                "bogus",
                "--json",
            ],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert document["command"] == "compare newave"
        assert document["status"] == "error"
        assert "bogus" in document["diagnostics"][0]["summary"]
        assert stderr == ""

    def test_plain_fails_before_comparing_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bad ``--format`` stops the run before the comparison, so nothing
        reaches stdout and the diagnostic goes to stderr."""
        _patch_compare_context(monkeypatch)
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            _never_compared,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, stdout, stderr = _invoke_main(
            [
                "compare",
                "newave",
                str(tmp_path / "nw"),
                str(novomodelo_dir),
                "--format",
                "bogus",
            ],
            monkeypatch,
        )

        assert code == 2
        assert stdout == ""
        assert "bogus" in stderr


class TestCompareDecompBadFormat:
    """The DECOMP track rejects a bad ``--format`` the same way, before it
    reads the deck: a deck directory that does not exist still exits 2."""

    def test_json_emits_error_envelope_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            _never_compared,
        )

        code, stdout, stderr = _invoke_main(
            [
                "compare",
                "decomp",
                str(tmp_path / "no-deck"),
                str(tmp_path),
                "--format",
                "bogus",
                "--json",
            ],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert document["command"] == "compare decomp"
        assert document["status"] == "error"
        assert "bogus" in document["diagnostics"][0]["summary"]
        assert stderr == ""


def _without_missing_file_note(
    diagnostics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The envelope's diagnostics less the ``report-file-missing`` note the
    case-identity check's read of ``hydros.json`` adds when no case surrounds
    the output directory."""
    return [d for d in diagnostics if d["code"] != "report-file-missing"]


def _fail_if_thermals_or_buses_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run output without hydros is compared without reading the thermals or
    buses the case would name."""

    def read(*_args: object, **_kwargs: object) -> object:
        pytest.fail("thermals.json or buses.json was read without a case")

    for reader in ("read_novomodelo_thermals", "read_novomodelo_buses"):
        monkeypatch.setattr(f"novomodelo_bridge.novomodelo.readers.{reader}", read)


@pytest.mark.parametrize(
    ("command", "target"),
    [
        ("newave", "comparators.newave.results.compare_results"),
        ("decomp", "comparators.decomp.results.build_decomp_dataset"),
    ],
)
def test_a_value_error_while_comparing_is_an_error_envelope(
    command: str,
    target: str,
    decomp_mini_run: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> object:
        raise ValueError("thermal code 5 appears twice on the compared side")

    monkeypatch.setattr(f"novomodelo_bridge.{target}", fail)
    if command == "newave":
        _patch_compare_context(monkeypatch)
        source = finished_run(tmp_path / "nw", "newave")
    else:
        _patch_decomp_alignment(monkeypatch)
        source = decomp_mini_run

    code, stdout, stderr = _invoke_main(
        ["compare", command, str(source), str(tmp_path), "--json"], monkeypatch
    )

    assert code == 2
    document = json.loads(stdout)
    assert document["command"] == f"compare {command}"
    assert document["status"] == "error"
    assert "appears twice" in document["diagnostics"][-1]["summary"]
    assert stderr == ""


class TestCompareDecompReadError:
    """``compare decomp``'s read-error ``except`` -> ``_fail(..., 2)``."""

    @staticmethod
    def _raise_read_error(*_args: object, **_kwargs: object) -> object:
        from novomodelo_bridge.novomodelo.readers import NovomodeloReadError

        raise NovomodeloReadError("bad parquet partition")

    def test_json_emits_error_envelope_exit_2(
        self, decomp_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._raise_read_error,
        )
        _patch_decomp_alignment(monkeypatch)

        code, stdout, stderr = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(tmp_path), "--json"],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert document["command"] == "compare decomp"
        assert document["status"] == "error"
        [failure] = _without_missing_file_note(document["diagnostics"])
        assert failure["code"] == "novomodelo-output-unreadable"
        assert "bad parquet partition" in failure["summary"]
        assert stderr == ""

    def test_plain_empty_stdout_stderr_diagnostic_exit_2(
        self, decomp_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._raise_read_error,
        )
        _patch_decomp_alignment(monkeypatch)

        code, stdout, stderr = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(tmp_path)],
            monkeypatch,
        )

        assert code == 2
        assert stdout == ""
        assert "bad parquet partition" in stderr


class TestCompareDecompCaseIdentity:
    """``compare decomp`` pairs the deck and the case by code, and refuses a case
    numbered by position or a run output of an earlier conversion (exit 2) before
    it builds any comparison."""

    @pytest.fixture(scope="class")
    @classmethod
    def converted_case(cls, tmp_path_factory: pytest.TempPathFactory) -> Path:
        """The mini deck converted once; each test copies it before editing."""
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        case_dir = tmp_path_factory.mktemp("converted") / "case"
        convert_decomp_case(DECOMP_MINI_DECK, case_dir, force=True)
        return case_dir

    @staticmethod
    def _output_dir(converted_case: Path, tmp_path: Path) -> Path:
        case_dir = tmp_path / "case"
        shutil.copytree(converted_case, case_dir)
        output_dir = case_dir / "output"
        output_dir.mkdir()
        return output_dir

    @staticmethod
    def _never_built(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the comparison was built for a mismatched case")

    @staticmethod
    def _fake_dataset(*_args: object, **_kwargs: object) -> ComparisonDataset:
        return _fake_decomp_dataset()

    def _compare_json(
        self, deck: Path, output_dir: Path, monkeypatch: pytest.MonkeyPatch, build: Any
    ) -> tuple[int, dict[str, Any]]:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset", build
        )
        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(deck), str(output_dir), "--json"], monkeypatch
        )
        return code, json.loads(stdout)

    def test_case_with_a_renamed_hydro_is_compared_and_noted(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        renamed = _case_hydro_ids(output_dir)[0]

        def _rename(hydros: list[dict[str, Any]]) -> None:
            hydros[0]["name"] = "ANOTHER-DECK-PLANT"

        _edit_case_hydros(output_dir, _rename)

        code, document = self._compare_json(
            decomp_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        [row] = _table_rows(document, "entity-renamed")
        assert (row[0], row[2], row[3]) == (renamed, "hydro", "ANOTHER-DECK-PLANT")

    def test_case_with_two_hydros_of_one_name_is_compared(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)

        def _repeat_a_name(hydros: list[dict[str, Any]]) -> None:
            hydros[1]["name"] = hydros[0]["name"]

        _edit_case_hydros(output_dir, _repeat_a_name)

        code, document = self._compare_json(
            decomp_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        [row] = _table_rows(document, "entity-renamed")
        assert row[0] == _case_hydro_ids(output_dir)[1]

    def test_output_without_a_case_notes_a_hydro_only_the_run_has(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "output"
        _write_run_hydros(
            output_dir, [*_case_hydro_ids(converted_case / "output"), 999]
        )

        code, document = self._compare_json(
            decomp_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        rows = _table_rows(document, "entity-one-sided")
        assert [row for row in rows if row[3] == "Novomodelo"] == [
            [999, "999", "hydro", "Novomodelo"]
        ]

    def test_run_output_holding_a_hydro_the_case_lacks_exits_2(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _write_run_hydros(output_dir, [*_case_hydro_ids(output_dir), 999])

        code, document = self._compare_json(
            decomp_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        [diagnostic] = [
            d for d in document["diagnostics"] if d["code"] == "case-deck-mismatch"
        ]
        assert "[999]" in diagnostic["summary"]

    def test_case_recorded_before_0_24_exits_2(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _record_bridge_version(output_dir, "0.23.2")
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._never_built,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 2
        _assert_refused_as_numbered_by_position(json.loads(stdout))

    def test_case_numbered_by_position_without_record_exits_2(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        (output_dir.parent / CONVERSION_MANIFEST_FILE).unlink(missing_ok=True)

        def _renumber_by_position(hydros: list[dict[str, Any]]) -> None:
            for position, hydro in enumerate(hydros):
                hydro["id"] = position

        _edit_case_hydros(output_dir, _renumber_by_position)
        _write_run_hydros(output_dir, _case_hydro_ids(output_dir))
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._never_built,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 2
        _assert_refused_as_numbered_by_position(json.loads(stdout))

    def test_run_output_of_an_earlier_conversion_exits_2(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _write_run_hydros(output_dir, [0, *_case_hydro_ids(output_dir)])
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._never_built,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert document["command"] == "compare decomp"
        _assert_refused_as_an_earlier_conversion(document)

    @pytest.mark.parametrize(
        "hydro_results", [True, False], ids=["hydro-results", "no-hydro-results"]
    )
    def test_run_output_of_the_case_is_compared(
        self,
        decomp_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hydro_results: bool,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        if hydro_results:
            _write_run_hydros(output_dir, _case_hydro_ids(output_dir))
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._fake_dataset,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 0
        document = json.loads(stdout)
        assert document["status"] != "error"
        assert not [
            d for d in document["diagnostics"] if d["code"] == "case-deck-mismatch"
        ]

    def test_output_without_a_case_or_hydro_results_is_compared(
        self, decomp_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._fake_dataset,
        )
        _fail_if_thermals_or_buses_are_read(monkeypatch)

        code, _, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 0

    def test_output_without_a_case_holding_hydro_0_exits_2(
        self, decomp_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output_dir = tmp_path / "output"
        _write_run_hydros(output_dir, [0])
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._never_built,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert document["command"] == "compare decomp"
        _assert_refused_as_numbered_by_position(document)

    def test_output_without_a_case_holding_the_decks_hydros_is_compared(
        self, decomp_mini_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.decomp.case import DecompCase

        output_dir = tmp_path / "output"
        deck_ids = DecompCase.from_directory(decomp_mini_run).id_map.hydro_ids
        _write_run_hydros(output_dir, list(deck_ids))
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            self._fake_dataset,
        )

        code, stdout, _ = _invoke_main(
            ["compare", "decomp", str(decomp_mini_run), str(output_dir), "--json"],
            monkeypatch,
        )

        assert code == 0
        assert json.loads(stdout)["status"] != "error"


class TestCompareNewaveCaseIdentity:
    """``compare newave`` pairs the deck and the case by code, and refuses a case
    numbered by position or a run output of an earlier conversion (exit 2) before
    it builds any comparison."""

    @pytest.fixture(scope="class")
    @classmethod
    def converted_case(cls, tmp_path_factory: pytest.TempPathFactory) -> Path:
        """The mini deck converted once; each test copies it before editing."""
        from novomodelo_bridge.newave.pipeline import convert_newave_case

        deck = Path(__file__).parent.parent / "decks" / "newave_mini"
        case_dir = tmp_path_factory.mktemp("converted") / "case"
        convert_newave_case(deck, case_dir, force=True)
        return case_dir

    @staticmethod
    def _output_dir(converted_case: Path, tmp_path: Path) -> Path:
        case_dir = tmp_path / "case"
        shutil.copytree(converted_case, case_dir)
        output_dir = case_dir / "output"
        output_dir.mkdir()
        return output_dir

    @staticmethod
    def _never_built(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the comparison was built for a mismatched case")

    @staticmethod
    def _fake_dataset(*_args: object, **_kwargs: object) -> ComparisonDataset:
        return _fake_results_dataset()

    def _compare_json(
        self, deck: Path, output_dir: Path, monkeypatch: pytest.MonkeyPatch, build: Any
    ) -> tuple[int, dict[str, Any]]:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results", build
        )
        code, stdout, _ = _invoke_main(
            ["compare", "newave", str(deck), str(output_dir), "--json"], monkeypatch
        )
        return code, json.loads(stdout)

    def test_case_with_a_renamed_hydro_is_compared_and_noted(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        renamed = _case_hydro_ids(output_dir)[0]

        def _rename(hydros: list[dict[str, Any]]) -> None:
            hydros[0]["name"] = "ANOTHER-DECK-PLANT"

        _edit_case_hydros(output_dir, _rename)

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        [row] = _table_rows(document, "entity-renamed")
        assert (row[0], row[2], row[3]) == (renamed, "hydro", "ANOTHER-DECK-PLANT")

    def test_case_recorded_before_0_24_exits_2(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _record_bridge_version(output_dir, "0.23.2")

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        _assert_refused_as_numbered_by_position(document)

    def test_case_numbered_by_position_without_record_exits_2(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        (output_dir.parent / CONVERSION_MANIFEST_FILE).unlink(missing_ok=True)

        def _renumber_by_position(hydros: list[dict[str, Any]]) -> None:
            for position, hydro in enumerate(hydros):
                hydro["id"] = position

        _edit_case_hydros(output_dir, _renumber_by_position)
        _write_run_hydros(output_dir, _case_hydro_ids(output_dir))

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        _assert_refused_as_numbered_by_position(document)

    def test_case_with_two_hydros_of_one_name_is_compared(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)

        def _repeat_a_name(hydros: list[dict[str, Any]]) -> None:
            hydros[1]["name"] = hydros[0]["name"]

        _edit_case_hydros(output_dir, _repeat_a_name)

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        [row] = _table_rows(document, "entity-renamed")
        assert row[0] == _case_hydro_ids(output_dir)[1]

    def test_run_output_of_an_earlier_conversion_exits_2(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _write_run_hydros(output_dir, [0, *_case_hydro_ids(output_dir)])

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        assert document["command"] == "compare newave"
        _assert_refused_as_an_earlier_conversion(document)

    @pytest.mark.parametrize(
        "hydro_results", [True, False], ids=["hydro-results", "no-hydro-results"]
    )
    def test_run_output_of_the_case_is_compared(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hydro_results: bool,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        if hydro_results:
            _write_run_hydros(output_dir, _case_hydro_ids(output_dir))

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        assert document["status"] != "error"
        assert not [
            d for d in document["diagnostics"] if d["code"] == "case-deck-mismatch"
        ]

    def test_output_without_a_case_holding_hydro_0_exits_2(
        self,
        newave_mini_run: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "output"
        _write_run_hydros(output_dir, [0])

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        assert document["command"] == "compare newave"
        _assert_refused_as_numbered_by_position(document)

    def test_output_without_a_case_holding_the_decks_hydros_is_compared(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "output"
        _write_run_hydros(output_dir, _case_hydro_ids(converted_case / "output"))

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        assert document["status"] != "error"

    def test_output_without_a_case_notes_a_hydro_only_the_run_has(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "output"
        _write_run_hydros(
            output_dir, [*_case_hydro_ids(converted_case / "output"), 999]
        )

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        rows = _table_rows(document, "entity-one-sided")
        assert [row for row in rows if row[3] == "Novomodelo"] == [
            [999, "999", "hydro", "Novomodelo"]
        ]

    def test_run_output_holding_a_hydro_the_case_lacks_exits_2(
        self,
        newave_mini_run: Path,
        converted_case: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = self._output_dir(converted_case, tmp_path)
        _write_run_hydros(output_dir, [*_case_hydro_ids(output_dir), 999])

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._never_built
        )

        assert code == 2
        [diagnostic] = [
            d for d in document["diagnostics"] if d["code"] == "case-deck-mismatch"
        ]
        assert "[999]" in diagnostic["summary"]

    def test_output_without_a_case_or_hydro_results_is_compared(
        self,
        newave_mini_run: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        _fail_if_thermals_or_buses_are_read(monkeypatch)

        code, document = self._compare_json(
            newave_mini_run, output_dir, monkeypatch, self._fake_dataset
        )

        assert code == 0
        assert document["status"] != "error"


def _compare_failure(name: str) -> Exception:
    from novomodelo_bridge.core import errors
    from novomodelo_bridge.novomodelo.readers import NovomodeloReadError

    failures: dict[str, Exception] = {
        "FieldParseError": errors.FieldParseError("bad field"),
        "UnsupportedSourceError": errors.UnsupportedSourceError("cannot carry"),
        "SourceFileError": errors.SourceFileError("no relato"),
        "NovomodeloOutputError": errors.NovomodeloOutputError("bad json"),
        "NovomodeloPartitionMissingError": (
            errors.NovomodeloPartitionMissingError("no partition")
        ),
        "NovomodeloReadError": NovomodeloReadError("bad parquet partition"),
    }
    return failures[name]


@pytest.mark.parametrize(
    ("name", "exit_code"),
    [
        ("FieldParseError", 1),
        ("UnsupportedSourceError", 1),
        ("SourceFileError", 1),
        ("NovomodeloOutputError", 2),
        ("NovomodeloPartitionMissingError", 2),
        ("NovomodeloReadError", 2),
    ],
)
def test_compare_decomp_exits_1_on_the_source_and_2_on_the_output(
    name: str,
    exit_code: int,
    decomp_mini_run: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from novomodelo_bridge.core.errors import diagnostic_from_exception

    def fail(*_args: object, **_kwargs: object) -> object:
        raise _compare_failure(name)

    monkeypatch.setattr(
        "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset", fail
    )
    _patch_decomp_alignment(monkeypatch)

    code, stdout, _ = _invoke_main(
        ["compare", "decomp", str(decomp_mini_run), str(tmp_path), "--json"],
        monkeypatch,
    )

    assert code == exit_code
    [diagnostic] = _without_missing_file_note(json.loads(stdout)["diagnostics"])
    expected = diagnostic_from_exception(_compare_failure(name), context="Compare")
    assert diagnostic["code"] == expected.code


_REPORT_NOTE = "emitted while the HTML report is built"


def _report_that_emits(_dataset: object, *, reference_label: str) -> str:
    from novomodelo_bridge.core import diagnostics as dx

    dx.emit(
        dx.Diagnostic(
            code="report-time-note",
            severity=dx.Severity.WARNING,
            category="Compare data",
            title="Report note",
            summary=_REPORT_NOTE,
        ),
        logger=_LOG,
    )
    return f"<html>{reference_label}</html>"


class TestCompareReportDiagnosticsReachTheRun:
    """A diagnostic the HTML report's charts emit while it is built (the
    per-bus hydro lookup's, for one) lands in the ``--json`` envelope, the
    ``comparison.json`` manifest and the plain-mode notes, on both tracks."""

    @staticmethod
    def _invoke(
        track: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        decomp_deck: Path,
        *extra: str,
    ) -> tuple[int, str, str, Path]:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.report_builder.build_comparison_report",
            _report_that_emits,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()
        if track == "newave":
            _patch_compare_context(monkeypatch)
            monkeypatch.setattr(
                "novomodelo_bridge.comparators.newave.results.compare_results",
                lambda **k: _fake_results_dataset(),
            )
            source = finished_run(tmp_path / "nw", "newave")
        else:
            monkeypatch.setattr(
                "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
                lambda *a, **k: _fake_decomp_dataset(),
            )
            source = decomp_deck
        out_dir = tmp_path / "artifacts"
        code, stdout, stderr = _invoke_main(
            [
                "compare",
                track,
                str(source),
                str(novomodelo_dir),
                "--format",
                "html,json",
                "--out-dir",
                str(out_dir),
                *extra,
            ],
            monkeypatch,
        )
        return code, stdout, stderr, out_dir

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_json_envelope_and_manifest_carry_it(
        self,
        track: str,
        decomp_mini_run: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        code, stdout, _stderr, out_dir = self._invoke(
            track, tmp_path, monkeypatch, decomp_mini_run, "--json"
        )

        assert code == 0
        envelope_codes = [d["code"] for d in json.loads(stdout)["diagnostics"]]
        assert "report-time-note" in envelope_codes
        manifest = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
        assert "report-time-note" in [d["code"] for d in manifest["diagnostics"]]
        assert (out_dir / "report.html").read_text(encoding="utf-8") == (
            f"<html>{track.upper()}</html>"
        )

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_plain_notes_show_it(
        self,
        track: str,
        decomp_mini_run: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        code, _stdout, stderr, _out_dir = self._invoke(
            track, tmp_path, monkeypatch, decomp_mini_run
        )

        assert code == 0
        assert "⚠ Report note" in stderr
        assert _REPORT_NOTE not in stderr
        assert "Details: -v, or comparison.json" in stderr

    @pytest.mark.parametrize("track", ["newave", "decomp"])
    def test_verbose_notes_show_it_in_full(
        self,
        track: str,
        decomp_mini_run: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        code, _stdout, stderr, _out_dir = self._invoke(
            track, tmp_path, monkeypatch, decomp_mini_run, "-v"
        )

        assert code == 0
        assert _REPORT_NOTE in stderr


class TestCompareNewaveSuccessStillExitsZero:
    """A successful ``compare newave`` still exits 0 through the routed helpers."""

    def test_success_exit_0(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_compare_context(monkeypatch)
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            lambda **k: _fake_results_dataset(),
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()

        code, _stdout, _stderr = _invoke_main(
            [
                "compare",
                "newave",
                str(finished_run(tmp_path / "nw", "newave")),
                str(novomodelo_dir),
            ],
            monkeypatch,
        )

        assert code == 0


class TestCompareNewaveSetupFindings:
    """What ``compare newave`` finds while it loads the case and aligns the
    entities reaches the verdict, even when the comparison then fails."""

    def test_json_failure_keeps_the_alignment_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from novomodelo_bridge.comparators.code_alignment import (
            CodedEntity,
            align_by_code,
        )
        from novomodelo_bridge.novomodelo.readers import NovomodeloReadError

        _patch_compare_context(monkeypatch)

        def _align_with_a_lone_plant(*_args: object) -> object:
            lone = align_by_code("hydro", [CodedEntity(7, "LONE")], [])
            return replace(empty_alignment(), hydros=lone)

        def _raise_read_error(*_args: object, **_kwargs: object) -> object:
            raise NovomodeloReadError("bad parquet partition")

        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.alignment.align_case_entities",
            _align_with_a_lone_plant,
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results",
            _raise_read_error,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        write_minimal_hydros_json(novomodelo_dir, [])

        code, stdout, _stderr = _invoke_main(
            [
                "compare",
                "newave",
                str(finished_run(tmp_path / "nw", "newave")),
                str(novomodelo_dir),
                "--json",
            ],
            monkeypatch,
        )

        assert code == 2
        document = json.loads(stdout)
        assert [(d["code"], d["severity"]) for d in document["diagnostics"]] == [
            ("entity-one-sided", "warning"),
            ("novomodelo-output-unreadable", "error"),
        ]


def _never_built(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("the comparison was built for a run that left no results")


class TestCompareSourceRunIncomplete:
    """A source directory whose run left none of its result tables stops both
    tracks with exit 1 before any comparison is built, and writes no report."""

    @staticmethod
    def _deck_without_results(track: str, tmp_path: Path) -> Path:
        deck = tmp_path / "deck"
        mini = {"newave": NEWAVE_MINI_DECK, "decomp": DECOMP_MINI_DECK}[track]
        shutil.copytree(mini, deck)
        return deck

    @staticmethod
    def _invoke(
        track: str,
        deck: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
    ) -> tuple[int, str, str, Path]:
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.newave.results.compare_results", _never_built
        )
        monkeypatch.setattr(
            "novomodelo_bridge.comparators.decomp.results.build_decomp_dataset",
            _never_built,
        )
        novomodelo_dir = tmp_path / "novomodelo"
        novomodelo_dir.mkdir()
        out_dir = tmp_path / "artifacts"
        code, stdout, stderr = _invoke_main(
            [
                "compare",
                track,
                str(deck),
                str(novomodelo_dir),
                "--format",
                "html,json",
                "--out-dir",
                str(out_dir),
                *extra,
            ],
            monkeypatch,
        )
        return code, stdout, stderr, out_dir

    @pytest.mark.parametrize(
        ("track", "tables"), [("newave", "MEDIAS-*.CSV"), ("decomp", "dec_oper_*.csv")]
    )
    def test_json_emits_error_envelope_exit_1(
        self, track: str, tables: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deck = self._deck_without_results(track, tmp_path)

        code, stdout, stderr, out_dir = self._invoke(
            track, deck, tmp_path, monkeypatch, "--json"
        )

        assert code == 1
        document = json.loads(stdout)
        assert (document["command"], document["status"]) == (
            f"compare {track}",
            "error",
        )
        [failure] = document["diagnostics"]
        assert failure["code"] == "source-run-incomplete"
        assert f"({tables})" in failure["summary"]
        assert failure["notes"] == [f"file: {deck}"]
        assert not out_dir.exists()
        assert stderr == ""

    @pytest.mark.parametrize(
        ("track", "tables"), [("newave", "MEDIAS-*.CSV"), ("decomp", "dec_oper_*.csv")]
    )
    def test_plain_empty_stdout_stderr_diagnostic_exit_1(
        self, track: str, tables: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deck = self._deck_without_results(track, tmp_path)

        code, stdout, stderr, _out_dir = self._invoke(
            track, deck, tmp_path, monkeypatch
        )

        assert code == 1
        assert stdout == ""
        assert "Comparison failed" in stderr
        assert tables in stderr

    def test_decomp_quotes_the_first_error_its_report_prints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        deck = self._deck_without_results("decomp", tmp_path)
        (deck / "relato.rv2").write_bytes(
            b"   LENDO ARQUIVO DE DADOS DE USINAS HIDRAULICAS ...\n\n"
            b"   ERRO: CANAL DE FUGA MED DA USINA CAMARGOS     NAO DEFINIDO\n"
            b"    ERRO : TIPO DA USINA    1 NAO DEFINIDO NO CADASTRO\n"
        )

        code, stdout, _stderr, _out_dir = self._invoke(
            "decomp", deck, tmp_path, monkeypatch, "--json"
        )

        assert code == 1
        [failure] = json.loads(stdout)["diagnostics"]
        assert failure["summary"].endswith(
            'The first error relato.rv2 reports is "ERRO: CANAL DE FUGA MED DA '
            'USINA CAMARGOS NAO DEFINIDO".'
        )
