"""Tests for dessem/exporters/fcf/core/ptoper_writer.py.

`ptoper_ds_ons_062026_rv1.dat` under `tests/fixtures/dessem_ptoper/` is the
`ptoper.dat` of the ONS official DESSEM deck of June 2026, RV1, day 6, kept
whole and byte for byte.
"""

import hashlib
from pathlib import Path

import pytest

from novomodelo_bridge.dessem.exporters.fcf.core import layout, ptoper_writer
from novomodelo_bridge.dessem.exporters.fcf.core.layout import LayoutError
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import (
    Ptoper,
    format_ptoper_value,
    ptoper_mismatch,
    read_ptoper,
    render_ptoper,
    write_ptoper,
)

_HEADER = (
    "&   PONTO DE OPERCAO",
    "&TOPER TPELEM ID  TP.VAR DI HI M DF HF M  VALORVAR ",
    "&TOPER xxxxxx xxx xxxxxx xx xx x xx xx x xxxxxxxxxx",
)
_LINE_86 = "PTOPER USIT    86 GERA    6  0 0 F             500."
_LINE_224 = "PTOPER USIT   224 GERA   27  0 0 F           123.45"

_OFFICIAL = (
    Path(__file__).parent.parent
    / "fixtures"
    / "dessem_ptoper"
    / "ptoper_ds_ons_062026_rv1.dat"
)
_OFFICIAL_SHA256 = "160eedb8587cb9c7f82949841ad218b1df28e8348cfabd2df50a623b1d4dc628"


def _lines(data: bytes) -> list[str]:
    return data.decode("ascii").split("\r\n")


@pytest.mark.parametrize(
    ("mw", "text"),
    [
        (500.0, "500."),
        (0.0, "0."),
        (-0.0, "0."),
        (100.0, "100."),
        (123.5, "123.5"),
        (123.456, "123.46"),
    ],
)
def test_format_ptoper_value_drops_trailing_zeros(mw: float, text: str) -> None:
    assert format_ptoper_value(mw) == text


def test_format_ptoper_value_refuses_a_value_wider_than_the_column() -> None:
    with pytest.raises(LayoutError, match="exceeds width 10"):
        format_ptoper_value(12345678.9)


def test_render_places_each_field_in_its_column() -> None:
    data = render_ptoper([Ptoper(86, 6, 500.0), Ptoper(224, 27, 123.45)])

    assert _lines(data)[3:] == [_LINE_86, _LINE_224]


def test_render_writes_the_official_header_crlf_and_no_final_break() -> None:
    data = render_ptoper([Ptoper(86, 6, 500.0)])

    assert _lines(data) == [*_HEADER, _LINE_86]
    assert data.count(b"\r\n") == 3
    assert b"\n" not in data.replace(b"\r\n", b"")
    assert not data.endswith(b"\n")


@pytest.mark.parametrize(
    "records",
    [
        [],
        [Ptoper(1000, 6, 1.0)],
        [Ptoper(0, 6, 1.0)],
        [Ptoper(86, 0, 1.0)],
        [Ptoper(86, 100, 1.0)],
    ],
    ids=["no-record", "code-1000", "code-0", "day-0", "day-100"],
)
def test_render_refuses_no_record_a_wide_code_or_a_bad_day(
    records: list[Ptoper],
) -> None:
    with pytest.raises(LayoutError):
        render_ptoper(records)


class TestOfficialFixture:
    """Test the official `ptoper.dat` against the reader and the renderer."""

    def test_fixture_is_the_official_file(self) -> None:
        data = _OFFICIAL.read_bytes()
        assert len(data) == 281
        assert hashlib.sha256(data).hexdigest() == _OFFICIAL_SHA256

    def test_reads_every_record(self) -> None:
        assert read_ptoper(_OFFICIAL.read_bytes()) == (
            Ptoper(86, 6, 500.0),
            Ptoper(224, 6, 0.0),
        )

    def test_rerender_matches_official_but_for_trailing_spaces(self) -> None:
        official = _OFFICIAL.read_bytes()
        rendered = render_ptoper(read_ptoper(official))

        assert [line.rstrip() for line in _lines(rendered)] == [
            line.rstrip() for line in _lines(official)
        ]


def _record_line(
    variable: str = "GERA",
    day: str = " 6",
    hour: str = " 0",
    half: str = "0",
    last_day: str = "F ",
) -> bytes:
    line = (
        f"PTOPER USIT    86 {variable}   {day} {hour} {half} {last_day}      "
        f"{'500.':>10}"
    )
    return "\r\n".join([*_HEADER, line]).encode("ascii")


class TestReadPtoper:
    def test_reads_what_the_renderer_writes(self) -> None:
        records = (Ptoper(86, 6, 500.0), Ptoper(224, 27, 123.45))

        assert read_ptoper(render_ptoper(records)) == records

    def test_comment_lines_and_lf_ends_are_accepted(self) -> None:
        data = render_ptoper([Ptoper(86, 6, 500.0)]).replace(b"\r\n", b"\n")

        assert read_ptoper(data) == (Ptoper(86, 6, 500.0),)

    @pytest.mark.parametrize(
        "data",
        [
            _record_line(variable="TENS"),
            _record_line(hour=" 1"),
            _record_line(half="1"),
            _record_line(last_day="12"),
        ],
        ids=["variable", "hour", "half-hour", "final-day"],
    )
    def test_read_refuses_a_record_this_writer_would_not_write(
        self, data: bytes
    ) -> None:
        with pytest.raises(LayoutError):
            read_ptoper(data)

    def test_read_refuses_a_field_that_cannot_be_read(self) -> None:
        data = _record_line(day="ab")

        with pytest.raises(LayoutError, match="cannot be read"):
            read_ptoper(data)

    def test_read_refuses_non_ascii_bytes(self) -> None:
        with pytest.raises(LayoutError, match="not ASCII"):
            read_ptoper("PTOPER é".encode())


def test_ptoper_mismatch_describes_each_difference() -> None:
    expected = [Ptoper(86, 6, 500.0), Ptoper(224, 6, 1.0)]
    actual = [Ptoper(86, 6, 500.0), Ptoper(224, 6, 0.0)]

    assert ptoper_mismatch(expected, actual) == (
        "PTOPER 2: expected (224, 6, 1.00), found (224, 6, 0.00)",
    )
    assert ptoper_mismatch(expected, actual[:1]) == (
        "PTOPER: 2 records expected, 1 found",
    )


def test_ptoper_mismatch_is_empty_for_equal_records() -> None:
    records = [Ptoper(86, 6, 500.0), Ptoper(224, 6, 123.456)]

    assert (
        ptoper_mismatch(records, [Ptoper(86, 6, 500.0), Ptoper(224, 6, 123.46)]) == ()
    )


class TestWritePtoper:
    def test_writes_the_file_atomically(self, tmp_path: Path) -> None:
        records = [Ptoper(86, 6, 500.0), Ptoper(224, 6, 0.0)]
        data = render_ptoper(records)
        target = tmp_path / "ptoper.dat"

        write_ptoper(data, records, target)

        assert target.read_bytes() == data
        assert [path.name for path in tmp_path.iterdir()] == ["ptoper.dat"]

    def test_failed_read_back_keeps_a_rejected_file_and_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [Ptoper(86, 6, 500.0)]
        data = render_ptoper(records)
        monkeypatch.setattr(
            ptoper_writer, "read_ptoper", lambda _: (Ptoper(86, 6, 400.0),)
        )

        with pytest.raises(LayoutError, match=r"kept as ptoper.dat.rejected"):
            write_ptoper(data, records, tmp_path / "ptoper.dat")

        assert not (tmp_path / "ptoper.dat").exists()
        assert (tmp_path / "ptoper.dat.rejected").read_bytes() == data

    def test_bytes_that_differ_with_equal_records_are_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [Ptoper(86, 6, 500.0)]
        data = render_ptoper(records)
        altered = data + b"\r\n& a comment the reader skips"

        def altering_write(path: Path, payload: bytes) -> None:
            path.write_bytes(altered)

        monkeypatch.setattr(layout, "write_durably", altering_write)
        with pytest.raises(LayoutError, match="bytes read back differ"):
            write_ptoper(data, records, tmp_path / "ptoper.dat")

        assert (tmp_path / "ptoper.dat.rejected").read_bytes() == altered

    def test_read_back_that_cannot_be_parsed_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [Ptoper(86, 6, 500.0)]
        data = render_ptoper(records)
        corrupted = data.replace(b"500.", b" nan")

        def corrupting_write(path: Path, payload: bytes) -> None:
            path.write_bytes(corrupted)

        monkeypatch.setattr(layout, "write_durably", corrupting_write)
        with pytest.raises(
            LayoutError,
            match=r"^ptoper\.dat read back could not be parsed: .*"
            r"; kept as ptoper\.dat\.rejected$",
        ):
            write_ptoper(data, records, tmp_path / "ptoper.dat")
