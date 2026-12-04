"""A DECOMP deck whose split plant, Itaipu, is not split into two frequency
halves fails as ``source-field-parse``.

Each case edits a copy of the DECOMP mini-deck so that Itaipu's ``MP`` and
``FD`` rows and its machine sets agree on one or on three frequencies.
``convert decomp`` stops on it with exit 1, and ``check decomp`` fails with
exit 2 and the same diagnostic, with or without a LIBS electrical file.

Tier-1: the refusal fires before anything is written, so nothing needs
``novomodelo``.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import pytest
from idecomp.decomp import Dadger
from idecomp.decomp.modelos.dadger import ACNUMCON, ACNUMMAQ
from typer.testing import CliRunner

from novomodelo_bridge.cli import app
from novomodelo_bridge.decomp.files import discover_decomp_files

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_ITAIPU = 66
_MP_60_HZ = "MP   66601.0001.0001.0001.000"
_FD_60_HZ = "FD   66601.0001.0001.0000.877"
_LIBS_FILE = "lib_restricao-eletrica-especial.csv"


def _ac(mnemonic: str, *values: int) -> str:
    """An Itaipu ``AC`` record without a date, so it applies from the first
    stage; *values* fill its fields from column 20, five columns each."""
    return f"AC  {_ITAIPU:3d}  {mnemonic}    " + "".join(f"{v:5d}" for v in values)


def _with_ac(lines: list[str], records: list[str]) -> str:
    first = next(i for i, line in enumerate(lines) if line.startswith("AC "))
    return "\n".join([*lines[:first], *records, *lines[first:]])


def _sixty_hz_rows(text: str) -> list[str]:
    lines = text.split("\n")
    assert lines.count(_MP_60_HZ) == lines.count(_FD_60_HZ) == 1
    return lines


def _one_frequency(text: str) -> str:
    """Itaipu keeps only its 50 Hz ``MP`` and ``FD`` rows, and one machine set."""
    lines = [
        line for line in _sixty_hz_rows(text) if line not in (_MP_60_HZ, _FD_60_HZ)
    ]
    return _with_ac(lines, [_ac("NUMCON", 1)])


def _three_frequencies(text: str) -> str:
    """Itaipu gains 55 Hz ``MP`` and ``FD`` rows, and a third machine set of
    ten machines."""
    lines: list[str] = []
    for line in _sixty_hz_rows(text):
        lines.append(line)
        if line in (_MP_60_HZ, _FD_60_HZ):
            lines.append(line[:7] + "55" + line[9:])
    return _with_ac(lines, [_ac("NUMCON", 3), _ac("NUMMAQ", 3, 10)])


#: Each case's edit, the frequencies it leaves Itaipu, and how the refusal
#: counts them.
_CASES: dict[str, tuple[Callable[[str], str], list[float], str]] = {
    "one frequency": (_one_frequency, [50.0], "1 frequency"),
    "three frequencies": (_three_frequencies, [50.0, 55.0, 60.0], "3 frequencies"),
}


def _deck(source: Path, tmp_path: Path, case: str, *, libs: bool) -> Path:
    """A copy of *source* edited as *case*, whose ``indices.csv`` names a LIBS
    electrical file with one restriction on Itaipu's first machine set when
    *libs*."""
    deck = tmp_path / "deck"
    shutil.copytree(source, deck)
    dadger = deck / "dadger.rv2"
    edit, _, _ = _CASES[case]
    dadger.write_text(edit(dadger.read_text(encoding="latin-1")), encoding="latin-1")
    if libs:
        with (deck / "indices.csv").open("a", encoding="utf-8") as index:
            index.write(f" RESTRICAO-ELETRICA-ESPECIAL ;eletricas ;{_LIBS_FILE}\n")
        (deck / _LIBS_FILE).write_text(
            "RESTRICAO-ELETRICA-INEQUACAO-PERIODO-PATAMAR;401;1;1;;"
            f"ger_conjh({_ITAIPU},1);<=;7000\n",
            encoding="utf-8",
        )
    return deck


@pytest.mark.parametrize("case", list(_CASES))
def test_the_edits_parse_as_intended(
    case: str, decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _deck(decomp_mini_deck, tmp_path, case, libs=True)
    dadger = Dadger.read(str(deck / "dadger.rv2"))
    _, frequencies, _ = _CASES[case]

    for register in (dadger.mp(df=True), dadger.fd(df=True)):
        rows = register[register["codigo_usina"] == _ITAIPU]
        assert sorted(rows["frequencia"]) == frequencies
    numcon = dadger.ac(_ITAIPU, ACNUMCON, df=True)
    assert numcon[numcon["codigo_usina"] == _ITAIPU]["numero_conjuntos"].tolist() == [
        len(frequencies)
    ]
    nummaq = dadger.ac(_ITAIPU, ACNUMMAQ, df=True)
    nummaq = nummaq[nummaq["codigo_usina"] == _ITAIPU]
    assert list(zip(nummaq["indice_conjunto"], nummaq["numero_maquinas"])) == (
        [(3, 10)] if len(frequencies) == 3 else []
    )
    assert discover_decomp_files(deck).libs_restricao_eletrica is not None


def _refusals(result: Any) -> list[dict[str, Any]]:
    document = json.loads(result.stdout)
    return [d for d in document["diagnostics"] if d["severity"] == "error"]


def _failed_checks(result: Any) -> list[str]:
    checks = json.loads(result.stdout)["summary"]["checks"]
    return [check["label"] for check in checks if not check["passed"]]


@pytest.mark.parametrize("libs", [False, True], ids=["without LIBS", "with LIBS"])
@pytest.mark.parametrize("case", list(_CASES))
def test_convert_and_check_decomp_refuse_the_deck(
    case: str, libs: bool, decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _deck(decomp_mini_deck, tmp_path, case, libs=libs)
    runner = CliRunner()

    convert = runner.invoke(
        app, ["convert", "decomp", str(deck), str(tmp_path / "out"), "--json"]
    )
    check = runner.invoke(app, ["check", "decomp", str(deck), "--json"])

    assert convert.exit_code == 1
    [converted] = _refusals(convert)
    assert converted["code"] == "source-field-parse"
    assert converted["notes"] == ["file: dadger.rvN", "field: MP/FD frequencia"]
    _, _, count = _CASES[case]
    assert f"plant {_ITAIPU} (ITAIPU)" in converted["summary"]
    assert count in converted["summary"]

    assert check.exit_code == 2
    assert _failed_checks(check) == ["Split plant frequency halves resolvable"]
    [checked] = _refusals(check)
    shown = ("code", "summary", "notes", "remediation")
    assert {k: checked[k] for k in shown} == {k: converted[k] for k in shown}
