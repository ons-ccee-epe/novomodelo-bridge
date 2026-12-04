"""A DECOMP deck whose CI and CE records share a contract number fails as
``source-field-parse``.

The source model numbers both record kinds in one index, so a CI numbered 1 and
a CE numbered 1 is a deck error. The test edits a copy of the DECOMP mini-deck
to carry such a pair. ``convert decomp`` stops on it with exit 1, and ``check
decomp`` fails with exit 2 and the same diagnostic when the deck has a LIBS
electrical file, the only input of ``check decomp`` that reads the contracts.

Tier-1: the refusal fires before anything is written, so nothing needs
``novomodelo``.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

from idecomp.decomp import Dadger
from typer.testing import CliRunner

from novomodelo_bridge.cli import app

if TYPE_CHECKING:
    from pathlib import Path

_LIBS_FILE = "lib_restricao-eletrica-especial.csv"
_LIBS_CARDS = (
    "RESTRICAO-ELETRICA-FORMULA; 601; ger_usih(1)\n"
    "RESTRICAO-ELETRICA-HORIZONTE-PERIODO; 601; 1; 4\n"
    "RESTRICAO-ELETRICA-LIMITES-FORMULA-PERIODO-PATAMAR; 601; 1; 4; 1; 0; 12000\n"
)


def _contract_record(kind: str, number: int, submarket: int, name: str) -> str:
    """A ``CI``/``CE`` record for stage 1, bounded by 50 MW at 10 per MWh on
    every block."""
    blocks = "".join(f"{0:5d}{50:5d}{10.0:10.2f}" for _ in range(3))
    return f"{kind:<4s}{number:03d}  {submarket:1d} {name:<10s}   {1:2d}   {blocks}"


def _deck(decomp_mini_deck: Path, tmp_path: Path) -> Path:
    deck = tmp_path / "deck"
    shutil.copytree(decomp_mini_deck, deck)
    dadger = deck / "dadger.rv2"
    lines = dadger.read_text(encoding="utf-8").split("\n")
    placeholder = next(i for i, line in enumerate(lines) if line.startswith("&CI  000"))
    lines[placeholder + 1 : placeholder + 1] = [
        _contract_record("CI", 1, 1, "IMPORT"),
        _contract_record("CE", 1, 2, "EXPORT"),
    ]
    dadger.write_text("\n".join(lines), encoding="utf-8")
    with (deck / "indices.csv").open("a", encoding="utf-8") as index:
        index.write(f" RESTRICAO-ELETRICA-ESPECIAL ;eletricas ;{_LIBS_FILE}\n")
    (deck / _LIBS_FILE).write_text(_LIBS_CARDS, encoding="utf-8")
    return deck


def _refusals(result: Any) -> list[dict[str, Any]]:
    document = json.loads(result.stdout)
    return [d for d in document["diagnostics"] if d["severity"] == "error"]


def test_the_edit_gives_one_number_to_a_ci_and_a_ce_record(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    dadger = Dadger.read(str(_deck(decomp_mini_deck, tmp_path) / "dadger.rv2"))

    assert dadger.ci(df=True)["numero_contrato"].tolist() == [1]
    assert dadger.ce(df=True)["numero_contrato"].tolist() == [1]


def test_convert_and_check_decomp_refuse_the_deck(
    decomp_mini_deck: Path, tmp_path: Path
) -> None:
    deck = _deck(decomp_mini_deck, tmp_path)
    runner = CliRunner()

    convert = runner.invoke(
        app, ["convert", "decomp", str(deck), str(tmp_path / "out"), "--json"]
    )
    check = runner.invoke(app, ["check", "decomp", str(deck), "--json"])

    assert convert.exit_code == 1
    [converted] = _refusals(convert)
    assert converted["code"] == "source-field-parse"
    assert converted["notes"] == ["file: dadger.rvN", "field: CI/CE numero_contrato"]
    assert converted["summary"].startswith("dadger.rvN gives contract number 1 to both")

    assert check.exit_code == 2
    checks = json.loads(check.stdout)["summary"]["checks"]
    assert [c["label"] for c in checks if not c["passed"]] == [
        "LIBS electrical restrictions translatable"
    ]
    [checked] = _refusals(check)
    shown = ("code", "summary", "notes", "remediation")
    assert {k: checked[k] for k in shown} == {k: converted[k] for k in shown}
