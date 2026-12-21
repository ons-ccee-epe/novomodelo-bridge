"""Tests for dessem/exporters/fcf/core/infofcf_writer.py.

`infofcf_ds_ons_122026_rv2.dat` under `tests/fixtures/dessem_infofcf/` is the
`infofcf.dat` of the ONS official DESSEM deck of 16 December 2026, December
RV2, DESSEM 22.0.6, written by DECODESS, kept whole and byte for byte.
"""

import hashlib
from pathlib import Path

import pytest
from cfinterface.files.registerfile import RegisterFile

from novomodelo_bridge.dessem.exporters.fcf.core import infofcf_writer, layout
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import (
    Benfut,
    Durpat,
    Gterf,
    InfofcfContent,
    Sisgnl,
    Tviag,
    content_mismatch,
    format_fixed,
    format_int,
    read_infofcf,
    render_infofcf,
    write_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.layout import LayoutError


class TestFormatFixed:
    """Test the 2-decimal column text."""

    @pytest.mark.parametrize("value", [-0.0, -0.004, -0.0049999])
    def test_negative_zero_is_written_as_zero(self, value: float) -> None:
        assert format_fixed(value) == "0.00"

    @pytest.mark.parametrize("value", [-0.005, -0.01])
    def test_negative_value_keeps_its_sign(self, value: float) -> None:
        assert format_fixed(value) == "-0.01"

    def test_value_is_rounded_once_and_unpadded(self) -> None:
        assert format_fixed(205.88) == "205.88"

    def test_value_at_width_limit_is_written(self) -> None:
        assert format_fixed(9999999.99, width=10) == "9999999.99"

    @pytest.mark.parametrize(
        "value", [10000000.0, -1000000.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_too_wide_value_raises(self, value: float) -> None:
        with pytest.raises(LayoutError) as excinfo:
            format_fixed(value, width=10)
        message = str(excinfo.value)
        assert repr(value) in message
        assert "width 10" in message

    def test_label_appears_in_message(self) -> None:
        with pytest.raises(LayoutError, match=r"^BENFUT value: "):
            format_fixed(10000000.0, label="BENFUT value")

    def test_message_has_no_label_when_none_given(self) -> None:
        with pytest.raises(LayoutError, match=r"^10000000\.0 "):
            format_fixed(10000000.0)


class TestFormatInt:
    """Test the integer column text."""

    def test_width_and_sign(self) -> None:
        assert format_int(999, width=3) == "999"
        with pytest.raises(LayoutError, match="1000"):
            format_int(1000, width=3)
        with pytest.raises(LayoutError, match="-1"):
            format_int(-1, width=3)

    def test_label_appears_in_message(self) -> None:
        with pytest.raises(LayoutError, match=r"^patamar: 1000 "):
            format_int(1000, label="patamar")


_RULE = "&" + "=" * 75
_FCFFIX_PADDING = " " * 82


def _content(
    tviag: tuple[Tviag, ...] = (),
    sisgnl: tuple[Sisgnl, ...] = (),
    durpat: tuple[Durpat, ...] = (),
    gterf: tuple[Gterf, ...] = (),
    benfut: tuple[Benfut, ...] = (),
) -> InfofcfContent:
    return InfofcfContent(
        tviag=tviag, sisgnl=sisgnl, durpat=durpat, gterf=gterf, benfut=benfut
    )


def _all_blocks() -> InfofcfContent:
    return _content(
        tviag=(Tviag(156), Tviag(162)),
        sisgnl=(Sisgnl(1, 2, 3), Sisgnl(3, 2, 3)),
        durpat=(Durpat(2, 1, 123.89), Durpat(2, 2, 316.31)),
        gterf=(Gterf(86, 2, 1, 0.0), Gterf(224, 2, 3, 12.5)),
        benfut=(Benfut(1, 1, 2.56), Benfut(11, 4, 289.25)),
    )


class TestRender:
    """Test the bytes of a rendered `infofcf.dat`."""

    def test_one_record_of_each_type(self) -> None:
        content = _content(
            tviag=(Tviag(156),),
            sisgnl=(Sisgnl(1, 2, 3),),
            durpat=(Durpat(2, 1, 123.89),),
            gterf=(Gterf(86, 2, 1, 0.0),),
            benfut=(Benfut(4, 1, 289.25),),
        )
        expected = (
            f"{_RULE}\r\n"
            "&Usinas com tempo de viagem\r\n"
            "& \r\n"
            "&       Mnem    Ind Num\r\n"
            "&XXXXX  XXXXXXX XXX XXX\r\n"
            "MAPFCF  TVIAG     1 156\r\n"
            "& \r\n"
            f"{_RULE}\r\n"
            "&Subsistemas com usinas termicas a GNL na FCF\r\n"
            "& \r\n"
            "&       Mnem   Ind Num Nlag Npat\r\n"
            "&XXXXX  XXXXXX XXX XXX XXX XXX\r\n"
            "MAPFCF  SISGNL   1   1   2   3\r\n"
            "& \r\n"
            f"{_RULE}\r\n"
            "&Duracoes dos patamares de carga para os periodos futuros na FCF\r\n"
            "& \r\n"
            "&       Mnem   Lag Pat    Dur (h)\r\n"
            "&XXXXX  XXXXXX XXX XXX  XXXXXXXXXX\r\n"
            "MAPFCF  DURPAT   2   1      123.89\r\n"
            "& \r\n"
            f"{_RULE}\r\n"
            "& Abatimentos futuros na FCF (GNL)\r\n"
            "& \r\n"
            "&      TpEnt IdEnt IdVar lag Pat    Valor        Justificativa\r\n"
            "XXXXXX XXXXXX XXX XXXXXX XXX XXX XXXXXXXXXX XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\r\n"
            f"FCFFIX USIT    86 GTERF    2   1       0.00 Usina termica GNL.{_FCFFIX_PADDING}\r\n"
            "& \r\n"
            f"{_RULE}\r\n"
            "& Beneficio futuro da geracao termica residual\r\n"
            "& \r\n"
            "&      ss  est CMO medio Novomodelo\r\n"
            "&XXXXX XXX XXX XXXXXXXXXX\r\n"
            "BENFUT   4   1     289.25\r\n"
            "&"
        )
        assert render_infofcf(content).decode("ascii") == expected

    def test_empty_blocks_are_omitted_with_their_header(self) -> None:
        text = render_infofcf(_content(benfut=(Benfut(1, 1, 2.56),))).decode("ascii")
        assert "MAPFCF" not in text
        assert "FCFFIX" not in text
        assert "Usinas com tempo de viagem" not in text
        assert "Abatimentos futuros" not in text
        assert text.startswith(f"{_RULE}\r\n& Beneficio futuro")

    def test_physical_layout_matches_the_official(self) -> None:
        data = render_infofcf(_all_blocks())
        lines = data.split(b"\r\n")
        assert data.isascii()
        assert lines[-1] == b"&"
        block_starts = [i for i, line in enumerate(lines) if line == _RULE.encode()]
        assert len(block_starts) == 5
        closing_lines = {start - 1 for start in block_starts[1:]}
        for start in block_starts:
            assert lines[start + 2] == b"& "
        for i, line in enumerate(lines):
            if line.startswith(b"FCFFIX"):
                assert len(line) == 144
            elif i in closing_lines or i - 2 in block_starts:
                assert line == b"& "
            else:
                assert not line.endswith(b" "), line

    def test_sequential_index_is_the_position(self) -> None:
        lines = render_infofcf(_all_blocks()).split(b"\r\n")
        assert b"MAPFCF  TVIAG     2 162" in lines
        assert b"MAPFCF  SISGNL   2   3   2   3" in lines

    def test_too_wide_value_is_refused(self) -> None:
        with pytest.raises(LayoutError, match="BENFUT"):
            render_infofcf(_content(benfut=(Benfut(1, 1, 12345678.9),)))

    def test_value_at_width_limit_keeps_its_decimals(self) -> None:
        lines = render_infofcf(_content(benfut=(Benfut(1, 1, 9999999.99),))).split(
            b"\r\n"
        )
        assert b"BENFUT   1   1 9999999.99" in lines

    def test_negative_zero_gterf_is_written_as_zero(self) -> None:
        lines = render_infofcf(_content(gterf=(Gterf(86, 2, 1, -0.0),))).split(b"\r\n")
        assert lines[5].startswith(b"FCFFIX USIT    86 GTERF    2   1       0.00 ")

    def test_empty_content_is_refused(self) -> None:
        with pytest.raises(LayoutError, match=r"^infofcf\.dat has no record$"):
            render_infofcf(_content())


_OFFICIAL = (
    Path(__file__).parent.parent
    / "fixtures"
    / "dessem_infofcf"
    / "infofcf_ds_ons_122026_rv2.dat"
)
_OFFICIAL_SHA256 = "94b5faec574d593a8e58fba2664ade44b14eacf648f990d7e24431a481934b98"


def _rounded(content: InfofcfContent) -> InfofcfContent:
    return InfofcfContent(
        tviag=content.tviag,
        sisgnl=content.sisgnl,
        durpat=tuple(r._replace(hours=round(r.hours, 2)) for r in content.durpat),
        gterf=tuple(r._replace(mw=round(r.mw, 2)) for r in content.gterf),
        benfut=tuple(r._replace(cmo=round(r.cmo, 2)) for r in content.benfut),
    )


class TestReadInfofcf:
    """Test reading a rendered `infofcf.dat` back."""

    def test_round_trip_keeps_records_to_two_decimals(self) -> None:
        content = _content(
            tviag=(Tviag(156), Tviag(162), Tviag(7)),
            sisgnl=(Sisgnl(1, 2, 3), Sisgnl(3, 2, 3)),
            durpat=(Durpat(2, 1, 123.894), Durpat(2, 2, 316.306)),
            gterf=(Gterf(86, 2, 1, -0.0), Gterf(224, 2, 3, 12.4987)),
            benfut=(Benfut(1, 1, 2.5649), Benfut(11, 4, -3.211)),
        )
        assert read_infofcf(render_infofcf(content)) == _rounded(content)

    def test_lines_without_carriage_return_are_read(self) -> None:
        data = render_infofcf(_all_blocks())
        assert read_infofcf(data.replace(b"\r\n", b"\n")) == _all_blocks()

    def test_out_of_sequence_index_raises(self) -> None:
        data = render_infofcf(_all_blocks()).replace(
            b"MAPFCF  TVIAG     2 162", b"MAPFCF  TVIAG     3 162"
        )
        with pytest.raises(LayoutError, match=r"^TVIAG record at line 7 has index 3"):
            read_infofcf(data)

    def test_out_of_sequence_sisgnl_index_raises(self) -> None:
        data = render_infofcf(_all_blocks()).replace(
            b"MAPFCF  SISGNL   1", b"MAPFCF  SISGNL   2"
        )
        with pytest.raises(LayoutError, match=r"^SISGNL record at line 14 has index 2"):
            read_infofcf(data)

    @pytest.mark.parametrize(
        ("written", "replacement", "label"),
        [
            (b"GTERF    2   3", b"GHMIN    2   3", "variable"),
            (b"Usina termica GNL.", b"Usina termica GN.", "justification"),
        ],
    )
    def test_wrong_fcffix_literal_raises(
        self, written: bytes, replacement: bytes, label: str
    ) -> None:
        data = render_infofcf(_all_blocks()).replace(written, replacement, 1)
        with pytest.raises(
            LayoutError, match=rf"^FCFFIX record at line \d+ has {label} "
        ):
            read_infofcf(data)

    def test_unreadable_field_raises(self) -> None:
        data = render_infofcf(_all_blocks()).replace(b"289.25", b"28x.25")
        with pytest.raises(
            LayoutError, match=r"^BENFUT record at line \d+ has a field"
        ):
            read_infofcf(data)

    @pytest.mark.parametrize("written", [b"       nan", b"      -inf", b"     1e300"])
    def test_value_that_does_not_fit_its_column_raises(self, written: bytes) -> None:
        data = render_infofcf(_all_blocks()).replace(b"    289.25", written)
        with pytest.raises(
            LayoutError,
            match=r"^BENFUT record at line \d+ has a value that does not fit its "
            r"column: CMO: ",
        ):
            read_infofcf(data)

    def test_non_ascii_bytes_raise(self) -> None:
        data = render_infofcf(_all_blocks()).replace(
            b"tempo de viagem", "tempo de viagem ç".encode("latin-1")
        )
        with pytest.raises(LayoutError, match=r"^infofcf\.dat is not ASCII"):
            read_infofcf(data)

    def test_reader_failure_is_a_layout_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_read(cls: type[RegisterFile], content: str) -> RegisterFile:
            raise RuntimeError("reader failed")

        monkeypatch.setattr(RegisterFile, "read", classmethod(failing_read))
        with pytest.raises(LayoutError, match=r"could not be read") as excinfo:
            read_infofcf(render_infofcf(_all_blocks()))
        assert isinstance(excinfo.value.__cause__, RuntimeError)


class TestOfficialFixture:
    """Test the official DECODESS `infofcf.dat` against the reader and writer."""

    def test_fixture_is_the_official_file(self) -> None:
        data = _OFFICIAL.read_bytes()
        assert len(data) == 2788
        assert hashlib.sha256(data).hexdigest() == _OFFICIAL_SHA256
        assert b"\r\n" in data
        assert data.endswith(b"&")

    def test_reads_every_record(self) -> None:
        content = read_infofcf(_OFFICIAL.read_bytes())
        assert [
            len(content.tviag),
            len(content.sisgnl),
            len(content.durpat),
            len(content.gterf),
            len(content.benfut),
        ] == [2, 2, 6, 6, 20]
        assert content.tviag == (Tviag(156), Tviag(162))
        assert content.sisgnl == (Sisgnl(1, 2, 3), Sisgnl(3, 2, 3))
        one_period = (Durpat(2, 1, 123.89), Durpat(2, 2, 316.31), Durpat(2, 3, 290.30))
        assert content.durpat == one_period * 2
        assert content.gterf == tuple(
            Gterf(plant, 2, block, 0.0) for plant in (86, 224) for block in (1, 2, 3)
        )
        assert content.benfut[0] == Benfut(1, 1, 2.56)
        assert content.benfut[-1] == Benfut(11, 4, 2.27)

    def test_rerender_matches_official_but_for_the_benfut_cmo_header(self) -> None:
        data = _OFFICIAL.read_bytes()
        decodess, ours = b"CMO medio Decomp\r\n", b"CMO medio Novomodelo\r\n"
        assert data.count(decodess) == 1
        assert render_infofcf(read_infofcf(data)) == data.replace(decodess, ours)


class TestContentMismatch:
    """Test the record-by-record comparison of two contents."""

    def test_equal_contents_have_no_mismatch(self) -> None:
        assert content_mismatch(_all_blocks(), _all_blocks()) == ()

    def test_values_compare_at_two_decimals(self) -> None:
        expected = _content(gterf=(Gterf(86, 2, 1, 0.001),))
        actual = _content(gterf=(Gterf(86, 2, 1, 0.004),))
        assert content_mismatch(expected, actual) == ()

    def test_negative_zero_equals_zero(self) -> None:
        expected = _content(benfut=(Benfut(1, 1, -0.0),))
        actual = _content(benfut=(Benfut(1, 1, 0.0),))
        assert content_mismatch(expected, actual) == ()

    def test_int_given_for_a_float_field_equals_the_float_read_back(self) -> None:
        expected = _content(gterf=(Gterf(86, 2, 1, 0),))
        actual = _content(gterf=(Gterf(86, 2, 1, 0.0),))
        assert content_mismatch(expected, actual) == ()

    def test_every_divergence_is_listed(self) -> None:
        durpat = (Durpat(2, 1, 123.89), Durpat(2, 2, 316.31))
        benfut = tuple(Benfut(1, stage, 2.56) for stage in range(1, 6))
        expected = _content(durpat=durpat, benfut=benfut)
        actual = _content(
            durpat=(durpat[0], durpat[1]._replace(hours=316.3)),
            benfut=(
                benfut[0]._replace(cmo=2.57),
                *benfut[1:4],
                benfut[4]._replace(cmo=-1.5),
            ),
        )
        assert content_mismatch(expected, actual) == (
            "DURPAT 2: expected (2, 2, 316.31), found (2, 2, 316.30)",
            "BENFUT 1: expected (1, 1, 2.56), found (1, 1, 2.57)",
            "BENFUT 5: expected (1, 5, 2.56), found (1, 5, -1.50)",
        )

    def test_integer_difference_is_listed(self) -> None:
        expected = _content(tviag=(Tviag(156), Tviag(162)))
        actual = _content(tviag=(Tviag(156), Tviag(163)))
        assert content_mismatch(expected, actual) == (
            "TVIAG 2: expected (162), found (163)",
        )

    def test_gterf_is_named_after_its_fcffix_record(self) -> None:
        expected = _content(gterf=(Gterf(86, 2, 1, 0.0),))
        actual = _content(gterf=(Gterf(86, 2, 2, 0.0),))
        assert content_mismatch(expected, actual) == (
            "FCFFIX 1: expected (86, 2, 1, 0.00), found (86, 2, 2, 0.00)",
        )

    def test_count_difference_is_listed(self) -> None:
        benfut = (Benfut(1, 1, 2.56), Benfut(1, 2, 2.56), Benfut(1, 3, 2.56))
        expected = _content(benfut=benfut)
        actual = _content(benfut=benfut[:2])
        assert content_mismatch(expected, actual) == (
            "BENFUT: 3 records expected, 2 found",
        )

    def test_count_difference_follows_its_type_record_mismatches(self) -> None:
        expected = _content(sisgnl=(Sisgnl(1, 2, 3),), benfut=(Benfut(1, 1, 2.56),))
        actual = _content(
            sisgnl=(Sisgnl(1, 2, 4), Sisgnl(3, 2, 3)), benfut=(Benfut(1, 1, 2.56),)
        )
        assert content_mismatch(expected, actual) == (
            "SISGNL 1: expected (1, 2, 3), found (1, 2, 4)",
            "SISGNL: 1 records expected, 2 found",
        )


def _target(tmp_path: Path) -> Path:
    return tmp_path / "infofcf.dat"


def _existing(tmp_path: Path) -> set[str]:
    return {path.name for path in tmp_path.iterdir()}


class TestWriteInfofcf:
    """Test the atomic, read-back-checked write of `infofcf.dat`."""

    def test_writes_and_leaves_no_partial(self, tmp_path: Path) -> None:
        content = _all_blocks()
        data = render_infofcf(content)
        write_infofcf(data, content, _target(tmp_path))
        assert _target(tmp_path).read_bytes() == data
        assert _existing(tmp_path) == {"infofcf.dat"}

    def test_mismatch_renames_partial_to_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _all_blocks()
        data = render_infofcf(content)
        changed = InfofcfContent(
            tviag=content.tviag,
            sisgnl=content.sisgnl,
            durpat=content.durpat,
            gterf=content.gterf,
            benfut=(content.benfut[0]._replace(cmo=2.57), content.benfut[1]),
        )
        monkeypatch.setattr(infofcf_writer, "read_infofcf", lambda _: changed)
        with pytest.raises(LayoutError) as excinfo:
            write_infofcf(data, content, _target(tmp_path))
        message = str(excinfo.value)
        assert message == (
            "BENFUT 1: expected (1, 1, 2.56), found (1, 1, 2.57)"
            "; kept as infofcf.dat.rejected"
        )
        assert (tmp_path / "infofcf.dat.rejected").read_bytes() == data
        assert _existing(tmp_path) == {"infofcf.dat.rejected"}

    def test_further_mismatches_are_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _all_blocks()
        changed = InfofcfContent(
            tviag=content.tviag,
            sisgnl=content.sisgnl,
            durpat=content.durpat[:1],
            gterf=content.gterf,
            benfut=tuple(r._replace(cmo=r.cmo + 1) for r in content.benfut),
        )
        monkeypatch.setattr(infofcf_writer, "read_infofcf", lambda _: changed)
        with pytest.raises(
            LayoutError,
            match=r"^DURPAT: 2 records expected, 1 found \(and 2 more\); kept as "
            r"infofcf\.dat\.rejected$",
        ):
            write_infofcf(render_infofcf(content), content, _target(tmp_path))
        assert _existing(tmp_path) == {"infofcf.dat.rejected"}

    def test_unparseable_read_back_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _all_blocks()
        data = render_infofcf(content)
        error = LayoutError("bad index")

        def failing_read(_: bytes) -> InfofcfContent:
            raise error

        monkeypatch.setattr(infofcf_writer, "read_infofcf", failing_read)
        with pytest.raises(LayoutError) as excinfo:
            write_infofcf(data, content, _target(tmp_path))
        assert str(excinfo.value) == (
            "infofcf.dat read back could not be parsed: bad index"
            "; kept as infofcf.dat.rejected"
        )
        assert excinfo.value.__cause__ is error
        assert (tmp_path / "infofcf.dat.rejected").read_bytes() == data
        assert _existing(tmp_path) == {"infofcf.dat.rejected"}

    def test_read_back_value_that_does_not_fit_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _all_blocks()
        corrupted = render_infofcf(content).replace(b"    289.25", b"       nan")

        def corrupting_write(path: Path, payload: bytes) -> None:
            path.write_bytes(corrupted)

        monkeypatch.setattr(layout, "write_durably", corrupting_write)
        with pytest.raises(
            LayoutError,
            match=r"^infofcf\.dat read back could not be parsed: BENFUT record .*"
            r"; kept as infofcf\.dat\.rejected$",
        ) as excinfo:
            write_infofcf(render_infofcf(content), content, _target(tmp_path))
        assert isinstance(excinfo.value.__cause__, LayoutError)
        assert (tmp_path / "infofcf.dat.rejected").read_bytes() == corrupted
        assert _existing(tmp_path) == {"infofcf.dat.rejected"}

    def test_bytes_that_differ_with_equal_records_are_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = _all_blocks()
        data = render_infofcf(content)
        with_lf = data.replace(b"\r\n", b"\n")

        def lf_write(path: Path, payload: bytes) -> None:
            path.write_bytes(with_lf)

        monkeypatch.setattr(layout, "write_durably", lf_write)
        with pytest.raises(
            LayoutError,
            match=r"^the bytes read back differ from the bytes written; kept as "
            r"infofcf\.dat\.rejected$",
        ):
            write_infofcf(data, content, _target(tmp_path))
        assert (tmp_path / "infofcf.dat.rejected").read_bytes() == with_lf

    def test_earlier_rejected_file_is_replaced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "infofcf.dat.rejected").write_bytes(b"earlier")
        content = _all_blocks()
        data = render_infofcf(content)

        def failing_read(_: bytes) -> InfofcfContent:
            raise LayoutError("bad index")

        monkeypatch.setattr(infofcf_writer, "read_infofcf", failing_read)
        with pytest.raises(LayoutError):
            write_infofcf(data, content, _target(tmp_path))
        assert (tmp_path / "infofcf.dat.rejected").read_bytes() == data

    def test_os_error_removes_the_partial(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_write(path: Path, payload: bytes) -> None:
            path.write_bytes(payload[:10])
            raise OSError("disk full")

        monkeypatch.setattr(layout, "write_durably", failing_write)
        content = _all_blocks()
        with pytest.raises(OSError, match="disk full"):
            write_infofcf(render_infofcf(content), content, _target(tmp_path))
        assert _existing(tmp_path) == set()

    def test_os_error_while_rejecting_leaves_no_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_read(_: bytes) -> InfofcfContent:
            raise LayoutError("bad index")

        def failing_replace(source: Path, destination: Path) -> None:
            raise OSError("rename failed")

        monkeypatch.setattr(infofcf_writer, "read_infofcf", failing_read)
        monkeypatch.setattr(layout.os, "replace", failing_replace)
        content = _all_blocks()
        with pytest.raises(OSError, match="rename failed"):
            write_infofcf(render_infofcf(content), content, _target(tmp_path))
        assert _existing(tmp_path) == set()
