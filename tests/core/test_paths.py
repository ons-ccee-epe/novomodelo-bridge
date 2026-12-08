"""Tests for the shared filename resolvers."""

from __future__ import annotations

import re
from pathlib import Path

from novomodelo_bridge.core.paths import find_case_insensitive, find_matching


def test_find_case_insensitive_mixed_case_hit_returns_path(tmp_path: Path) -> None:
    target = tmp_path / "CaSo.DAT"
    target.write_text("data", encoding="utf-8")

    assert find_case_insensitive(tmp_path, "caso.dat") == target


def test_find_case_insensitive_miss_returns_none(tmp_path: Path) -> None:
    assert find_case_insensitive(tmp_path, "missing.dat") is None


def test_find_case_insensitive_non_directory_returns_none(tmp_path: Path) -> None:
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")

    assert find_case_insensitive(not_a_dir, "anything.dat") is None


_TABLE = re.compile(r"^dec_oper_\w+\.csv$", re.IGNORECASE)


def test_find_matching_returns_the_first_match_in_name_order(tmp_path: Path) -> None:
    (tmp_path / "dec_oper_usit.csv").touch()
    (tmp_path / "DEC_OPER_SIST.CSV").touch()
    (tmp_path / "relato.rv2").touch()

    assert find_matching(tmp_path, _TABLE) == tmp_path / "DEC_OPER_SIST.CSV"


def test_find_matching_skips_directories(tmp_path: Path) -> None:
    (tmp_path / "dec_oper_sist.csv").mkdir()

    assert find_matching(tmp_path, _TABLE) is None


def test_find_matching_missing_directory_returns_none(tmp_path: Path) -> None:
    assert find_matching(tmp_path / "absent", _TABLE) is None
