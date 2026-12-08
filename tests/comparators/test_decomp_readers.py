"""Tests for the DECOMP output readers.

Synthetic tables for the parsing contracts, plus small real-format result
file excerpts under ``tests/fixtures/decomp_results/`` for the file layout:
the ``dec_oper_*`` and ``decomp.tim`` excerpts come from the
sintetizador-decomp project's test mocks; ``avl_cortesfpha_dec``,
``eco_fpha_`` and ``dec_desvfpha`` are trimmed from a March 2026 weekly run;
``dec_oper_sist`` is the head of an October 2026 run written by DECOMP 32.15.1;
``relgnl.rv2`` is the whole GNL report of an April 2026 RV2 run written by
DECOMP 32.0.1.
"""

from __future__ import annotations

import shutil
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest
from idecomp.decomp import (
    DecDesvFpha,
    DecEstatFpha,
    Decomptim,
    DecOperEvap,
    DecOperGnl,
    DecOperRee,
    DecOperRheSoft,
    EcoFpha,
    Relato,
    Relgnl,
)

from novomodelo_bridge.comparators.decomp.readers import (
    _read_dec_oper,
    _read_relato_table,
    _resolve_relato,
    _resolve_relato2,
    _resolve_result_file,
    _resolve_revisioned_file,
    _TableReader,
    read_avl_cortesfpha,
    read_dec_desvfpha,
    read_dec_estatfpha,
    read_dec_oper_evap,
    read_dec_oper_gnl,
    read_dec_oper_ree,
    read_dec_oper_rhesoft,
    read_dec_oper_sist,
    read_decomp_tim,
    read_eco_fpha,
    read_or_note,
    read_relato2_costs,
    read_relato_convergence,
    read_relato_costs,
    read_relato_membership,
    read_relgnl_operation,
    require_run_results,
)
from novomodelo_bridge.comparators.decomp.results import reconcile_kdollars_to_reais
from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import SourceRunIncompleteError

_RESULTS_EXCERPT = Path(__file__).resolve().parents[1] / "fixtures" / "decomp_results"


class _StubFile:
    def __init__(self, table: pd.DataFrame | None) -> None:
        self.tabela = table


class _StubTimFile:
    """Stub for a `Decomptim.read(...)` result, carrying `tempos_etapas`."""

    def __init__(self, table: pd.DataFrame | None) -> None:
        self.tempos_etapas = table


def _stub_reader(table: pd.DataFrame | None) -> _TableReader:
    class _Reader:
        @staticmethod
        def read(path: str, version: str | None = None) -> _StubFile:
            return _StubFile(table)

    return _Reader


class _StubRelatoFile:
    """Stub for a `Relato.read(...)` result, carrying named pandas tables
    (e.g. ``convergencia=...``, ``balanco_energetico=...``)."""

    def __init__(self, **tables: pd.DataFrame | None) -> None:
        for name, table in tables.items():
            setattr(self, name, table)


class TestResolveResultFile:
    """`_resolve_result_file`: root-only, case-insensitive discovery."""

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        """A file present only under `saidas/` is a miss -- the clean break
        retiring the saidas-first union."""
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_ree.csv").touch()
        assert _resolve_result_file(tmp_path, "dec_oper_ree.csv") is None

    def test_root_resolves(self, tmp_path: Path) -> None:
        target = tmp_path / "dec_oper_sist.csv"
        target.touch()
        assert _resolve_result_file(tmp_path, "dec_oper_sist.csv") == target

    def test_root_resolves_even_when_saidas_present(self, tmp_path: Path) -> None:
        """`saidas/` is never consulted, even when a copy sits there too."""
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_sist.csv").touch()
        root_copy = tmp_path / "dec_oper_sist.csv"
        root_copy.touch()
        assert _resolve_result_file(tmp_path, "dec_oper_sist.csv") == root_copy

    def test_case_insensitive_in_root(self, tmp_path: Path) -> None:
        target = tmp_path / "DEC_OPER_SIST.CSV"
        target.touch()
        assert _resolve_result_file(tmp_path, "dec_oper_sist.csv") == target

    def test_absent_from_root_returns_none(self, tmp_path: Path) -> None:
        assert _resolve_result_file(tmp_path, "dec_oper_ree.csv") is None


class TestResolveRelato:
    """`_resolve_relato`: same root-only resolution for relato.rvN."""

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "relato.rv2").touch()
        assert _resolve_relato(tmp_path) is None

    def test_root_resolves(self, tmp_path: Path) -> None:
        target = tmp_path / "relato.rv2"
        target.touch()
        assert _resolve_relato(tmp_path) == target

    def test_absent_from_root_returns_none(self, tmp_path: Path) -> None:
        assert _resolve_relato(tmp_path) is None


class TestResolveRevisionedFile:
    """`_resolve_revisioned_file`: the shared root-only ``<stem>.rvN``
    resolver behind `_resolve_relato` and the FPHA readers."""

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_estatfpha.rv2").touch()
        assert _resolve_revisioned_file(tmp_path, "dec_estatfpha") is None

    def test_root_resolves(self, tmp_path: Path) -> None:
        target = tmp_path / "dec_desvfpha.rv3"
        target.touch()
        assert _resolve_revisioned_file(tmp_path, "dec_desvfpha") == target

    def test_root_resolves_even_when_saidas_present(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "eco_fpha.rv2").touch()
        root_copy = tmp_path / "eco_fpha.rv2"
        root_copy.touch()
        assert _resolve_revisioned_file(tmp_path, "eco_fpha") == root_copy

    def test_absent_from_root_returns_none(self, tmp_path: Path) -> None:
        assert _resolve_revisioned_file(tmp_path, "eco_fpha") is None

    def test_does_not_match_a_different_stem(self, tmp_path: Path) -> None:
        (tmp_path / "dec_estatfpha.rv2").touch()
        assert _resolve_revisioned_file(tmp_path, "dec_desvfpha") is None


class _StubDecEstatFphaFile:
    """Stub for a `DecEstatFpha.read(...)` result, carrying
    `estatisticas_desvios`."""

    def __init__(self, table: pd.DataFrame | None) -> None:
        self.estatisticas_desvios = table


class TestReadDecDesvfpha:
    """`read_dec_desvfpha`: per-hydro FPHA deviation table."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_desvfpha.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "codigo_usina": [1],
                "estagio": [1],
                "volume_total_hm3": [500.0],
                "vazao_turbinada_m3s": [80.0],
                "vazao_vertida_m3s": [0.0],
                "geracao_hidraulica_fph": [37.68],
                "geracao_hidraulica_fpha": [37.61],
                "desvio_absoluto_MW": [-0.07],
                "desvio_percentual": [-0.19],
            }
        )
        monkeypatch.setattr(
            DecDesvFpha,
            "read",
            staticmethod(lambda _path: _StubFile(stub_table)),
        )
        result = read_dec_desvfpha(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        assert "geracao_hidraulica_fpha" in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_desvfpha.rv2").touch()
        with pytest.raises(FileNotFoundError, match="dec_desvfpha") as exc_info:
            read_dec_desvfpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_desvfpha") as exc_info:
            read_dec_desvfpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_desvfpha.rv2").touch()
        monkeypatch.setattr(
            DecDesvFpha,
            "read",
            staticmethod(lambda _path: _StubFile(pd.DataFrame())),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_desvfpha(tmp_path)

    def test_result_excerpt_parses(self) -> None:
        df = read_dec_desvfpha(_RESULTS_EXCERPT)
        assert df.height == 6
        row = df.row(0, named=True)
        assert (row["codigo_usina"], row["estagio"], row["patamar"]) == (1, 1, 1)
        assert row["geracao_hidraulica_fph"] == pytest.approx(37.68)
        assert row["altura_montante"] == pytest.approx(912.40)
        assert row["influencia_vertimento_canal_fuga"] == 1


class TestReadAvlCortesfpha:
    """`read_avl_cortesfpha`: the source model's fitted FPHA planes."""

    def test_result_excerpt_parses(self) -> None:
        df = read_avl_cortesfpha(_RESULTS_EXCERPT)
        assert df.height == 8
        row = df.row(0, named=True)
        assert (row["codigo_usina"], row["estagio"]) == (1, 1)
        assert row["fator_correcao"] == pytest.approx(0.998159)
        assert row["rhs"] == pytest.approx(-11.02219458)
        assert row["coeficiente_volume_util"] == pytest.approx(0.02227763)
        assert row["coeficiente_vazao_turbinada"] == pytest.approx(0.21441074)
        assert row["coeficiente_vazao_vertida"] == pytest.approx(-0.00440108)
        assert row["coeficiente_vazao_lateral"] == 0.0

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="avl_cortesfpha_dec") as exc_info:
            read_avl_cortesfpha(tmp_path)
        assert str(tmp_path) in str(exc_info.value)


class TestReadEcoFpha:
    """`read_eco_fpha`: per-hydro/stage FPHA fitting-grid echo."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "eco_fpha.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "codigo_usina": [1],
                "estagio": [1],
                "numero_pontos_volume_armazenado": [5],
                "volume_armazenado_minimo": [387.3],
                "volume_armazenado_maximo": [656.1],
                "numero_pontos_vazao_turbinada": [5],
                "vazao_turbinada_minima": [0.0],
                "vazao_turbinada_maxima": [210.7],
            }
        )
        monkeypatch.setattr(
            EcoFpha,
            "read",
            staticmethod(lambda _path: _StubFile(stub_table)),
        )
        result = read_eco_fpha(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        assert "numero_pontos_volume_armazenado" in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "eco_fpha.rv2").touch()
        with pytest.raises(FileNotFoundError, match="eco_fpha") as exc_info:
            read_eco_fpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="eco_fpha") as exc_info:
            read_eco_fpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "eco_fpha.rv2").touch()
        monkeypatch.setattr(
            EcoFpha,
            "read",
            staticmethod(lambda _path: _StubFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_eco_fpha(tmp_path)

    def test_result_excerpt_drops_the_closing_separator_row(self) -> None:
        df = read_eco_fpha(_RESULTS_EXCERPT)
        assert df["codigo_usina"].to_list() == [1, 2, 4]
        assert df.schema["codigo_usina"] == pl.Int64
        assert df.schema["estagio"] == pl.Int64
        row = df.row(0, named=True)
        assert row["vazao_turbinada_maxima"] == pytest.approx(217.2)
        assert row["volume_armazenado_minimo"] == pytest.approx(631.6)
        assert row["geracao_maxima"] == pytest.approx(46.0)

    def test_name_without_the_underscore_is_read(self, tmp_path: Path) -> None:
        shutil.copy(_RESULTS_EXCERPT / "eco_fpha_.rv2", tmp_path / "eco_fpha.rv2")
        assert read_eco_fpha(tmp_path)["codigo_usina"].to_list() == [1, 2, 4]


class TestReadDecEstatfpha:
    """`read_dec_estatfpha`: deck-wide FPHA deviation summary."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_estatfpha.rv2").touch()
        stub_table = pd.DataFrame({"variavel": ["DESVIO MEDIO (MW)"], "valor": [3.83]})
        monkeypatch.setattr(
            DecEstatFpha,
            "read",
            staticmethod(lambda _path: _StubDecEstatFphaFile(stub_table)),
        )
        result = read_dec_estatfpha(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        assert result["variavel"][0] == "DESVIO MEDIO (MW)"

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_estatfpha.rv2").touch()
        with pytest.raises(FileNotFoundError, match="dec_estatfpha") as exc_info:
            read_dec_estatfpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_estatfpha") as exc_info:
            read_dec_estatfpha(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_none_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_estatfpha.rv2").touch()
        monkeypatch.setattr(
            DecEstatFpha,
            "read",
            staticmethod(lambda _path: _StubDecEstatFphaFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_estatfpha(tmp_path)


class TestReadDecOperCore:
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_oper_sist.csv"):
            _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(None))

    def test_missing_file_names_case_dir_only(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as exc_info:
            _read_dec_oper(tmp_path, "dec_oper_ree.csv", _stub_reader(None))
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        """A file present only under `saidas/` is a miss: `_resolve_result_file`
        returns `None` and `_read_dec_oper` raises `FileNotFoundError` naming
        only `case_dir`."""
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_sist.csv").touch()
        with pytest.raises(FileNotFoundError) as exc_info:
            _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(None))
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_found_in_root_only(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_sist.csv").touch()
        table = pd.DataFrame({"estagio": [1, 2], "cmo": [10.0, 12.0]})
        result = _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(table))
        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 2)

    def test_empty_parse_raises(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_sist.csv").touch()
        with pytest.raises(ValueError, match="parsed empty"):
            _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(None))
        with pytest.raises(ValueError, match="parsed empty"):
            _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(pd.DataFrame()))

    def test_returns_polars_frame(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_sist.csv").touch()
        table = pd.DataFrame({"estagio": [1, 2], "cmo": [10.0, 12.0]})
        result = _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(table))
        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 2)

    def test_a_file_is_parsed_once_until_it_changes(self, tmp_path: Path) -> None:
        path = tmp_path / "dec_oper_sist.csv"
        path.write_text("1", encoding="utf-8")
        parsed: list[str] = []
        table = pd.DataFrame({"estagio": [1], "cmo": [10.0]})

        class _Counting:
            @staticmethod
            def read(path: str, version: str | None = None) -> _StubFile:
                parsed.append(path)
                return _StubFile(table)

        _read_dec_oper(tmp_path, "dec_oper_sist.csv", _Counting)
        _read_dec_oper(tmp_path, "dec_oper_sist.csv", _Counting)
        assert len(parsed) == 1
        path.write_text("12", encoding="utf-8")
        _read_dec_oper(tmp_path, "dec_oper_sist.csv", _Counting)
        assert len(parsed) == 2


_LAYOUTS = {"31.0.2": "v31", "31.1.2": "v31_1", "32.9": "v32_9"}


def _banner(release: str) -> str:
    return (
        "*" * 71
        + "\n*  CEPEL: DECOMP     - Versao "
        + release
        + " - Jul/2026(L)              *\n"
        + "*" * 71
        + "\n"
    )


def _layout_recorder(seen: list[str | None]) -> _TableReader:
    table = pd.DataFrame({"estagio": [1], "cmo": [10.0]})

    class _Reader:
        VERSIONS = _LAYOUTS

        @staticmethod
        def read(path: str, version: str | None = None) -> _StubFile:
            seen.append(version)
            return _StubFile(table)

    return _Reader


class TestDecOperLayoutByRelease:
    """`_read_dec_oper` reads each file in the layout of the release that wrote it."""

    @pytest.mark.parametrize(
        ("release", "layout"),
        [
            ("32.15.1_coin", "32.9"),
            ("32.9", "32.9"),
            ("33.0", "32.9"),
            ("31.21", "31.1.2"),
            ("31.1.2", "31.1.2"),
            ("31.0.5", "31.0.2"),
        ],
    )
    def test_newest_layout_not_newer_than_the_release_compared_as_numbers(
        self, tmp_path: Path, release: str, layout: str
    ) -> None:
        (tmp_path / "dec_oper_sist.csv").write_text(
            _banner(release), encoding="latin-1"
        )
        seen: list[str | None] = []
        _read_dec_oper(tmp_path, "dec_oper_sist.csv", _layout_recorder(seen))
        assert seen == [layout]

    def test_file_without_banner_reads_in_the_default_layout(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "dec_oper_sist.csv").write_text("estagio;cmo\n")
        seen: list[str | None] = []
        _read_dec_oper(tmp_path, "dec_oper_sist.csv", _layout_recorder(seen))
        assert seen == [None]

    def test_reader_without_layouts_reads_in_its_default(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_sist.csv").write_text(_banner("32.15.1"))
        table = pd.DataFrame({"estagio": [1], "cmo": [10.0]})
        result = _read_dec_oper(tmp_path, "dec_oper_sist.csv", _stub_reader(table))
        assert result.shape == (1, 2)

    def test_release_older_than_every_layout_raises(self, tmp_path: Path) -> None:
        (tmp_path / "dec_oper_sist.csv").write_text(_banner("30.5"))
        with pytest.raises(ValueError, match=r"DECOMP 30\.5, older than every layout"):
            _read_dec_oper(tmp_path, "dec_oper_sist.csv", _layout_recorder([]))

    def test_dec_oper_sist_from_32_15_reads_the_ande_column_unshifted(
        self, tmp_path: Path
    ) -> None:
        shutil.copy(_RESULTS_EXCERPT / "dec_oper_sist.csv", tmp_path)
        first = read_dec_oper_sist(tmp_path).row(0, named=True)
        assert first["ande_MW"] == pytest.approx(3842.0)
        assert first["itaipu_50MW"] == pytest.approx(6992.0)
        assert first["deficit_MW"] == pytest.approx(0.0)
        assert first["earm_final_MWmes"] == pytest.approx(117684.14)
        assert first["cmo"] == pytest.approx(46.68)


class TestRealDeckReaders:
    def test_relato_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="relato"):
            read_relato_convergence(tmp_path)


class TestReadRelatoConvergenceDiscovery:
    """Tier-1: `read_relato_convergence` resolves a root-only report; a
    `saidas/`-only report is a miss."""

    def test_finds_root_relato(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "iteracao": [1],
                "zinf": [1.0],
                "zsup": [1.0],
                "gap_percentual": [0.0],
            }
        )
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(convergencia=stub_table)),
        )
        result = read_relato_convergence(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1

    def test_saidas_only_relato_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "relato.rv2").touch()
        with pytest.raises(FileNotFoundError, match="relato") as exc_info:
            read_relato_convergence(tmp_path)
        assert "saidas/" not in str(exc_info.value)


class TestReadRelatoTable:
    """`_read_relato_table`: shared helper behind every relato reader."""

    def test_a_report_is_parsed_once_until_it_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        relato = tmp_path / "relato.rv2"
        relato.write_text("1", encoding="latin-1")
        table = pd.DataFrame({"iteracao": [1]})
        parsed: list[str] = []

        def _read(path: str) -> _StubRelatoFile:
            parsed.append(path)
            return _StubRelatoFile(
                convergencia=table,
                relatorio_operacao_custos=table,
                uhes_rees_submercados=table,
            )

        monkeypatch.setattr(Relato, "read", staticmethod(_read))
        read_relato_convergence(tmp_path)
        read_relato_costs(tmp_path)
        read_relato_membership(tmp_path)
        assert len(parsed) == 1
        relato.write_text("12", encoding="latin-1")
        read_relato_convergence(tmp_path)
        assert len(parsed) == 2

    def test_missing_relato_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="relato"):
            _read_relato_table(tmp_path, "convergencia")

    def test_none_table_raises_naming_attr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(balanco_energetico=None)),
        )
        with pytest.raises(ValueError, match="balanco_energetico"):
            _read_relato_table(tmp_path, "balanco_energetico")

    def test_empty_table_raises_naming_attr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(
                lambda _path: _StubRelatoFile(balanco_energetico=pd.DataFrame())
            ),
        )
        with pytest.raises(ValueError, match="balanco_energetico"):
            _read_relato_table(tmp_path, "balanco_energetico")

    def test_finds_root_relato(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        stub_table = pd.DataFrame({"nome_submercado": ["SUDESTE"]})
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(balanco_energetico=stub_table)),
        )
        result = _read_relato_table(tmp_path, "balanco_energetico")
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1

    def test_saidas_only_relato_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "relato.rv2").touch()
        with pytest.raises(FileNotFoundError, match="relato") as exc_info:
            _read_relato_table(tmp_path, "balanco_energetico")
        assert "saidas/" not in str(exc_info.value)


class TestReadRelatoCosts:
    """`read_relato_costs`: per-(stage, scenario) operating cost table."""

    def test_returns_expected_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [1],
                "cenario": [1],
                "probabilidade": [1.0],
                "custo_futuro": [1234.5],
                "custo_presente": [678.9],
                "geracao_termica": [50.0],
                "violacao_desvio": [0.0],
                "penalidade_vertimento_reservatorio": [0.0],
                "penalidade_vertimento_fio": [0.0],
                "violacao_turbinamento_reservatorio": [0.0],
                "violacao_turbinamento_fio": [0.0],
                "penalidade_intercambio": [0.0],
                "cmo_SE": [100.0],
            }
        )
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(
                lambda _path: _StubRelatoFile(relatorio_operacao_custos=stub_table)
            ),
        )
        result = read_relato_costs(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        for column in (
            "custo_presente",
            "custo_futuro",
            "geracao_termica",
            "penalidade_intercambio",
            "penalidade_vertimento_reservatorio",
        ):
            assert column in result.columns

    def test_none_table_raises_naming_attr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(relatorio_operacao_custos=None)),
        )
        with pytest.raises(ValueError, match="relatorio_operacao_custos"):
            read_relato_costs(tmp_path)

    def test_missing_relato_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="relato"):
            read_relato_costs(tmp_path)


class TestResolveRelato2:
    """`_resolve_relato2`: root-only resolution for relato2.rvN, distinct from
    relato.rvN (the relato resolver must not pick up relato2 or vice versa)."""

    def test_root_resolves(self, tmp_path: Path) -> None:
        target = tmp_path / "relato2.rv2"
        target.touch()
        assert _resolve_relato2(tmp_path) == target

    def test_does_not_match_relato(self, tmp_path: Path) -> None:
        (tmp_path / "relato.rv2").touch()
        assert _resolve_relato2(tmp_path) is None

    def test_absent_returns_none(self, tmp_path: Path) -> None:
        assert _resolve_relato2(tmp_path) is None


class TestReadRelato2Costs:
    """`read_relato2_costs`: the fan-stage per-(stage, scenario) cost table
    from relato2.rvN, raising like every other reader when it is absent or
    has no cost table."""

    def test_absent_relato2_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=r"relato2\.rvN"):
            read_relato2_costs(tmp_path)

    def test_reads_fan_stage_costs_with_probabilities(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato2.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [4, 4],
                "cenario": [1, 2],
                "probabilidade": [0.504438, 0.495562],
                "custo_futuro": [0.0, 0.0],
                "custo_presente": [1300.0, 300.0],
                "geracao_termica": [1300.0, 300.0],
                "penalidade_intercambio": [0.0, 0.0],
            }
        )
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(
                lambda _path: _StubRelatoFile(relatorio_operacao_custos=stub_table)
            ),
        )
        result = read_relato2_costs(tmp_path)
        assert result.height == 2
        assert set(result["estagio"].to_list()) == {4}
        assert "probabilidade" in result.columns

    def test_empty_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato2.rv2").touch()
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(relatorio_operacao_custos=None)),
        )
        with pytest.raises(ValueError, match="relatorio_operacao_custos"):
            read_relato2_costs(tmp_path)


class TestReadRelatoMembership:
    """`read_relato_membership`: hydro -> REE -> submarket membership table."""

    def test_returns_the_documented_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        stub_table = pd.DataFrame(
            {
                "codigo_usina": [1, 2],
                "nome_usina": ["CAMARGOS", "FURNAS"],
                "codigo_ree": [10, 10],
                "nome_ree": ["SUDESTE", "SUDESTE"],
                "codigo_submercado": [1, 1],
                "nome_submercado": ["SE", "SE"],
                "nome_submercado_newave": ["SUDESTE", "SUDESTE"],
            }
        )
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(
                lambda _path: _StubRelatoFile(uhes_rees_submercados=stub_table)
            ),
        )
        result = read_relato_membership(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 2
        for column in (
            "codigo_usina",
            "nome_usina",
            "codigo_ree",
            "nome_ree",
            "codigo_submercado",
            "nome_submercado",
            "nome_submercado_newave",
        ):
            assert column in result.columns

    def test_none_table_raises_naming_attr(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relato.rv2").touch()
        monkeypatch.setattr(
            Relato,
            "read",
            staticmethod(lambda _path: _StubRelatoFile(uhes_rees_submercados=None)),
        )
        with pytest.raises(ValueError, match="uhes_rees_submercados"):
            read_relato_membership(tmp_path)

    def test_missing_relato_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="relato"):
            read_relato_membership(tmp_path)


class TestReadDecOperGnl:
    """`read_dec_oper_gnl`: anticipated-thermal operation, root-only file."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_gnl.csv").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [1],
                "codigo_usina": [1],
                "custo_incremental": [5.0],
                "geracao_MW": [100.0],
                "custo_geracao": [42.0],
            }
        )
        monkeypatch.setattr(
            DecOperGnl,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(stub_table)),
        )
        result = read_dec_oper_gnl(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        assert "custo_geracao" in result.columns
        assert "geracao_MW" in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_gnl.csv").touch()
        with pytest.raises(FileNotFoundError, match="dec_oper_gnl.csv") as exc_info:
            read_dec_oper_gnl(tmp_path)
        assert "saidas/" not in str(exc_info.value)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_oper_gnl.csv"):
            read_dec_oper_gnl(tmp_path)

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_gnl.csv").touch()
        monkeypatch.setattr(
            DecOperGnl,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_oper_gnl(tmp_path)

    def test_result_excerpt_parses(self) -> None:
        df = read_dec_oper_gnl(_RESULTS_EXCERPT)
        assert df.height > 0


class TestReadRelgnlOperation:
    """`read_relgnl_operation`: the GNL report's operation table, per stage,
    scenario and signalled period."""

    def test_result_excerpt_parses_every_period(self) -> None:
        df = read_relgnl_operation(_RESULTS_EXCERPT)

        santa_cruz = df.filter(
            (pl.col("nome_usina") == "SANTA CRUZ") & (pl.col("cenario") == 1)
        )
        assert santa_cruz.select("estagio", "semana", "custo").rows() == [
            (1, "Sem  8*", 14966.6),
            (1, "Sem  9*", 14966.6),
            (1, "Sem 10", 14966.6),
            (1, "Sem 11", 14966.6),
            (1, "Sem 12", 14966.6),
            (1, "MENSAL", 74833.2),
            (4, "Mes  4", 75322.4),
        ]
        assert df.filter(pl.col("estagio") == 4)[
            "probabilidade"
        ].unique().sort().to_list() == [
            pytest.approx(0.479705),
            pytest.approx(0.520295),
        ]

    def test_result_excerpt_reads_patamar_durations_of_100_h_or_more_in_full(
        self,
    ) -> None:
        df = read_relgnl_operation(_RESULTS_EXCERPT)

        assert {
            "geracao_patamar_1",
            "geracao_patamar_2",
            "geracao_patamar_3",
            "duracao_patamar_1",
            "duracao_patamar_2",
            "duracao_patamar_3",
            "custo",
        } <= set(df.columns)
        monthly = df.filter(
            (pl.col("nome_usina") == "SANTA CRUZ")
            & (pl.col("cenario") == 1)
            & pl.col("semana").is_in(["MENSAL", "Mes  4"])
        ).select(
            "estagio",
            "semana",
            "duracao_patamar_1",
            "duracao_patamar_2",
            "duracao_patamar_3",
        )
        expected = [
            (1, "MENSAL", 63.92, 277.01, 389.58),
            (4, "Mes  4", 67.72, 280.80, 381.98),
        ]
        rows = monthly.rows()
        assert [row[:2] for row in rows] == [row[:2] for row in expected]
        for row, want in zip(rows, expected, strict=True):
            assert row[2:] == pytest.approx(want[2:])

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="relgnl"):
            read_relgnl_operation(tmp_path)

    def test_a_report_without_the_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "relgnl.rv0").touch()
        monkeypatch.setattr(
            Relgnl,
            "read",
            staticmethod(
                lambda _path: SimpleNamespace(relatorio_operacao_termica=None)
            ),
        )
        with pytest.raises(ValueError, match="relatorio_operacao_termica"):
            read_relgnl_operation(tmp_path)


class TestReadDecOperRee:
    """`read_dec_oper_ree`: per-REE energy operation (ENA / EARM)."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_ree.csv").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [1],
                "no": [1],
                "cenario": [1],
                "codigo_ree": [10],
                "nome_ree": ["SUDESTE"],
                "codigo_submercado": [1],
                "nome_submercado": ["SE"],
                "ena_MWmes": [1000.0],
                "earm_inicial_MWmes": [5000.0],
                "earm_inicial_percentual": [50.0],
                "earm_final_MWmes": [4800.0],
                "earm_final_percentual": [48.0],
                "earm_maximo_MWmes": [10000.0],
            }
        )
        monkeypatch.setattr(
            DecOperRee,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(stub_table)),
        )
        result = read_dec_oper_ree(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        for column in ("codigo_ree", "nome_ree", "ena_MWmes", "earm_final_MWmes"):
            assert column in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_ree.csv").touch()
        with pytest.raises(FileNotFoundError, match="dec_oper_ree.csv") as exc_info:
            read_dec_oper_ree(tmp_path)
        assert "saidas/" not in str(exc_info.value)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_oper_ree.csv"):
            read_dec_oper_ree(tmp_path)

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_ree.csv").touch()
        monkeypatch.setattr(
            DecOperRee,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_oper_ree(tmp_path)

    def test_result_excerpt_parses(self) -> None:
        df = read_dec_oper_ree(_RESULTS_EXCERPT)
        assert df.height > 0
        assert "patamar" not in df.columns


class TestReadDecOperEvap:
    """`read_dec_oper_evap`: per-hydro/stage reservoir evaporation.
    Verified columns against idecomp 1.14.2's
    ``DecOperEvap.tabela``."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_evap.csv").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [1],
                "no": [1],
                "cenario": [1],
                "codigo_usina": [10],
                "nome_usina": ["A"],
                "codigo_submercado": [1],
                "codigo_ree": [100],
                "volume_util_inicial_hm3": [500.0],
                "volume_util_inicial_percentual": [70.0],
                "volume_util_final_hm3": [490.0],
                "volume_util_final_percentual": [68.0],
                "evaporacao_modelo_hm3": [10.5],
                "evaporacao_calculada_hm3": [10.0],
                "desvio_absoluto_hm3": [-0.5],
                "desvio_percentual": [-4.76],
            }
        )
        monkeypatch.setattr(
            DecOperEvap,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(stub_table)),
        )
        result = read_dec_oper_evap(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        for column in (
            "estagio",
            "no",
            "cenario",
            "codigo_usina",
            "nome_usina",
            "codigo_submercado",
            "codigo_ree",
            "volume_util_inicial_hm3",
            "volume_util_inicial_percentual",
            "volume_util_final_hm3",
            "volume_util_final_percentual",
            "evaporacao_modelo_hm3",
            "evaporacao_calculada_hm3",
            "desvio_absoluto_hm3",
            "desvio_percentual",
        ):
            assert column in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_evap.csv").touch()
        with pytest.raises(FileNotFoundError, match="dec_oper_evap.csv") as exc_info:
            read_dec_oper_evap(tmp_path)
        assert "saidas/" not in str(exc_info.value)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_oper_evap.csv"):
            read_dec_oper_evap(tmp_path)

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_evap.csv").touch()
        monkeypatch.setattr(
            DecOperEvap,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_oper_evap(tmp_path)


class TestReadDecOperRheSoft:
    """`read_dec_oper_rhesoft`: RHE soft-constraint achieved LHS vs limit."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_rhesoft.csv").touch()
        stub_table = pd.DataFrame(
            {
                "estagio": [4],
                "no": [4],
                "cenario": [1],
                "codigo_restricao": [101],
                "limite_MW": [10191.52],
                "valor_MW": [34550.64],
                "violacao_absoluta_MW": [0.0],
                "violacao_percentual": [0.0],
            }
        )
        monkeypatch.setattr(
            DecOperRheSoft,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(stub_table)),
        )
        result = read_dec_oper_rhesoft(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.height == 1
        for column in (
            "estagio",
            "no",
            "cenario",
            "codigo_restricao",
            "limite_MW",
            "valor_MW",
            "violacao_absoluta_MW",
            "violacao_percentual",
        ):
            assert column in result.columns

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_rhesoft.csv").touch()
        with pytest.raises(FileNotFoundError, match="dec_oper_rhesoft.csv") as exc_info:
            read_dec_oper_rhesoft(tmp_path)
        assert "saidas/" not in str(exc_info.value)

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dec_oper_rhesoft.csv") as exc_info:
            read_dec_oper_rhesoft(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_empty_parse_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "dec_oper_rhesoft.csv").touch()
        monkeypatch.setattr(
            DecOperRheSoft,
            "read",
            staticmethod(lambda _path, version=None: _StubFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_dec_oper_rhesoft(tmp_path)


class TestReadDecompTim:
    """`read_decomp_tim`: wall-clock timing table from ``decomp.tim``."""

    def test_finds_root_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "decomp.tim").touch()
        stub_table = pd.DataFrame(
            {
                "Etapa": ["Leitura de Dados", "Convergencia", "Tempo Total"],
                "Tempo": [
                    timedelta(seconds=1),
                    timedelta(minutes=5),
                    timedelta(minutes=6, seconds=1),
                ],
            }
        )
        monkeypatch.setattr(
            Decomptim,
            "read",
            staticmethod(lambda _path: _StubTimFile(stub_table)),
        )
        result = read_decomp_tim(tmp_path)
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["Etapa", "Tempo"]
        assert result.height == 3

    def test_saidas_only_is_not_found(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "decomp.tim").touch()
        with pytest.raises(FileNotFoundError, match="decomp.tim") as exc_info:
            read_decomp_tim(tmp_path)
        assert "saidas/" not in str(exc_info.value)

    def test_missing_file_raises_naming_case_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="decomp.tim") as exc_info:
            read_decomp_tim(tmp_path)
        message = str(exc_info.value)
        assert str(tmp_path) in message
        assert "saidas/" not in message

    def test_none_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "decomp.tim").touch()
        monkeypatch.setattr(
            Decomptim,
            "read",
            staticmethod(lambda _path: _StubTimFile(None)),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_decomp_tim(tmp_path)

    def test_empty_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "decomp.tim").touch()
        monkeypatch.setattr(
            Decomptim,
            "read",
            staticmethod(lambda _path: _StubTimFile(pd.DataFrame())),
        )
        with pytest.raises(ValueError, match="parsed empty"):
            read_decomp_tim(tmp_path)

    def test_result_excerpt_parses(self) -> None:
        df = read_decomp_tim(_RESULTS_EXCERPT)
        assert df.height > 0
        assert "total" in " ".join(df["Etapa"].to_list()).lower()


class TestReconcileKdollarsToReais:
    """`reconcile_kdollars_to_reais`: the single k$ -> R$ conversion site."""

    @pytest.mark.parametrize(
        ("kdollars", "reais"),
        [(1.0, 1000.0), (2.5, 2500.0), (0.0, 0.0)],
    )
    def test_applies_thousand_factor(self, kdollars: float, reais: float) -> None:
        assert reconcile_kdollars_to_reais(kdollars) == reais

    def test_docstring_names_kdollar_provenance(self) -> None:
        docstring = reconcile_kdollars_to_reais.__doc__
        assert docstring is not None
        assert "k$" in docstring


class TestReadOrNote:
    """`read_or_note`: a reader's raise becomes the report-file finding."""

    _EFFECT = "the report leaves out the section."

    def test_a_read_table_is_returned_without_a_finding(self, tmp_path: Path) -> None:
        table = pl.DataFrame({"estagio": [1]})

        with dx.collect() as collected:
            result = read_or_note(lambda _d: table, "x.csv", tmp_path, self._EFFECT)

        assert result is table
        assert collected == []

    def test_an_absent_file_is_a_note(self, tmp_path: Path) -> None:
        with dx.collect() as collected:
            result = read_or_note(read_dec_oper_sist, "x.csv", tmp_path, self._EFFECT)

        assert result is None
        [note] = collected
        assert (note.code, note.severity) == ("report-file-missing", dx.Severity.INFO)
        assert note.summary == f"x.csv was not found, so {self._EFFECT}"

    def test_an_optional_absent_file_is_no_finding(self, tmp_path: Path) -> None:
        with dx.collect() as collected:
            result = read_or_note(
                read_avl_cortesfpha,
                "x.rvN",
                tmp_path,
                self._EFFECT,
                note_missing=False,
            )

        assert result is None
        assert collected == []

    @pytest.mark.parametrize("note_missing", [True, False])
    def test_an_empty_parse_is_a_warning(
        self, tmp_path: Path, note_missing: bool
    ) -> None:
        (tmp_path / "avl_cortesfpha_dec.rv0").touch()

        with dx.collect() as collected:
            result = read_or_note(
                read_avl_cortesfpha,
                "x.rvN",
                tmp_path,
                self._EFFECT,
                note_missing=note_missing,
            )

        assert result is None
        [warning] = collected
        assert (warning.code, warning.severity) == (
            "report-file-unreadable",
            dx.Severity.WARNING,
        )
        assert warning.summary == f"x.rvN could not be read, so {self._EFFECT}"


class TestRequireRunResults:
    """`require_run_results`: a deck directory without any ``dec_oper_*.csv``
    is a DECOMP run that left nothing to compare."""

    @pytest.mark.parametrize("name", ["dec_oper_usie.csv", "DEC_OPER_SIST.CSV"])
    def test_any_operation_table_lets_the_comparison_run(
        self, tmp_path: Path, name: str
    ) -> None:
        (tmp_path / name).touch()

        require_run_results(tmp_path)

    def test_a_table_under_saidas_does_not_count(self, tmp_path: Path) -> None:
        saidas = tmp_path / "saidas"
        saidas.mkdir()
        (saidas / "dec_oper_sist.csv").touch()

        with pytest.raises(SourceRunIncompleteError, match=r"\(dec_oper_\*\.csv\)"):
            require_run_results(tmp_path)

    def test_without_a_report_no_error_is_quoted(self, tmp_path: Path) -> None:
        with pytest.raises(SourceRunIncompleteError) as exc_info:
            require_run_results(tmp_path)

        assert str(exc_info.value).endswith("so there is nothing to compare.")
        assert exc_info.value.path == str(tmp_path)

    def test_quotes_the_first_error_line_of_the_report(self, tmp_path: Path) -> None:
        (tmp_path / "relato.rv2").write_bytes(
            "   LENDO ARQUIVO DE DADOS DE USINAS HIDRAULICAS ...\n"
            "   ERRO: USINA   SEM  VOLUME MÁXIMO\n"
            "    ERRO : TIPO DA USINA    2 NAO DEFINIDO\n".encode("latin-1")
        )

        with pytest.raises(
            SourceRunIncompleteError,
            match=r'relato\.rv2 reports is "ERRO: USINA SEM VOLUME MÁXIMO"\.$',
        ):
            require_run_results(tmp_path)

    def test_a_report_without_errors_is_not_quoted(self, tmp_path: Path) -> None:
        (tmp_path / "relato.rv2").write_bytes(b"   LENDO ARQUIVO ...\n   OK!\n")

        with pytest.raises(SourceRunIncompleteError) as exc_info:
            require_run_results(tmp_path)

        assert "first error" not in str(exc_info.value)
