"""Text serializer for DESSEM's `ptoper.dat`, the file that fixes the operating point.

The export writes one `PTOPER USIT <code> GERA` record per GNL plant: the
plant's generation, fixed from 00:00 of its start day to the end of the study.
Columns, 1-based: `PTOPER` 1-6, `USIT` 8-11, plant code 15-17, `GERA` 19-22,
start day 26-27, start hour 29-30, half-hour flag 32, final day `F` 34, value
42-51 right-aligned. The value drops its trailing zeros, keeping the point
(`500.00` is `500.`).

The rendered file has the three comment lines of the ONS deck, CRLF line ends
and no line break after the last record.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from cfinterface.components.floatfield import FloatField
from cfinterface.components.integerfield import IntegerField
from cfinterface.components.line import Line
from cfinterface.components.literalfield import LiteralField
from cfinterface.components.register import Register
from cfinterface.files.registerfile import RegisterFile

from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import format_fixed
from novomodelo_bridge.dessem.exporters.fcf.core.layout import (
    LayoutError,
    write_verified,
)


class Ptoper(NamedTuple):
    """A GNL plant's generation fixed from the start of *start_day* to the end."""

    plant_code: int
    start_day: int
    mw: float


class _PtoperRegister(Register):
    IDENTIFIER = "PTOPER"
    IDENTIFIER_DIGITS = 6
    LINE = Line(
        [
            LiteralField(4, 7),
            IntegerField(3, 14),
            LiteralField(4, 18),
            IntegerField(2, 25),
            IntegerField(2, 28),
            IntegerField(1, 31),
            LiteralField(2, 33),
            FloatField(10, 41, 2),
        ]
    )


class _PtoperFile(RegisterFile):
    REGISTERS = [_PtoperRegister]


_HEADER = (
    "&   PONTO DE OPERCAO",
    "&TOPER TPELEM ID  TP.VAR DI HI M DF HF M  VALORVAR ",
    "&TOPER xxxxxx xxx xxxxxx xx xx x xx xx x xxxxxxxxxx",
)
_ENTITY = "USIT"
_VARIABLE = "GERA"
_UNTIL_THE_END = "F"
_MAX_CODE = 999
_MAX_DAY = 99


def format_ptoper_value(mw: float) -> str:
    """Return *mw* at 2 decimals without trailing zeros, keeping the point.

    Raises:
        LayoutError: *mw* is not finite, or its text is wider than the column.
    """
    return format_fixed(mw, label="PTOPER GERA value").rstrip("0")


def _within(value: int, high: int, label: str) -> int:
    if not 1 <= value <= high:
        raise LayoutError(f"{label} {value!r} is outside 1-{high}")
    return value


def _record_line(record: Ptoper) -> str:
    code = _within(record.plant_code, _MAX_CODE, "PTOPER plant code")
    day = _within(record.start_day, _MAX_DAY, "PTOPER start day")
    value = format_ptoper_value(record.mw)
    return f"PTOPER USIT   {code:>3} GERA   {day:>2}  0 0 F       {value:>10}"


def render_ptoper(records: Sequence[Ptoper]) -> bytes:
    """Return the `ptoper.dat` bytes for *records*, in the given order.

    Raises:
        LayoutError: *records* is empty, or a code, day or value does not fit
            its column.
    """
    if not records:
        raise LayoutError("ptoper.dat has no record")
    lines = [*_HEADER, *map(_record_line, records)]
    return "\r\n".join(lines).encode("ascii")


def _check_literal(found: object, expected: object, label: str, line: int) -> None:
    if found != expected:
        raise LayoutError(
            f"PTOPER record at line {line} has {label} {found!r}, expected {expected!r}"
        )


def read_ptoper(data: bytes) -> tuple[Ptoper, ...]:
    """Return the records of the `ptoper.dat` in *data*; comment lines are
    skipped, and lines may end in CRLF or LF and carry trailing spaces.

    Raises:
        LayoutError: *data* is not ASCII, a field cannot be read, a record is
            not a `USIT` `GERA` record fixed from hour 0 to the end of the
            study, or a value does not fit its column at 2 decimals.
    """
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as error:
        raise LayoutError(f"ptoper.dat is not ASCII: {error}") from error
    try:
        registers = list(_PtoperFile.read(text).data)
    # cfinterface documents no exception types, and callers handle only LayoutError.
    except Exception as error:
        raise LayoutError(f"ptoper.dat could not be read: {error}") from error

    records: list[Ptoper] = []
    # cfinterface puts an empty root register before the first line, so the
    # list index is the 1-based line number.
    for line_number, register in enumerate(registers):
        if not isinstance(register, _PtoperRegister):
            continue
        if any(field is None for field in register.data):
            raise LayoutError(
                f"PTOPER record at line {line_number} has a field that cannot be read"
            )
        entity, code, variable, day, hour, half_hour, final_day, mw = register.data
        _check_literal(entity, _ENTITY, "entity", line_number)
        _check_literal(variable, _VARIABLE, "variable", line_number)
        _check_literal(hour, 0, "start hour", line_number)
        _check_literal(half_hour, 0, "half-hour flag", line_number)
        _check_literal(final_day, _UNTIL_THE_END, "final day", line_number)
        try:
            format_ptoper_value(mw)
        except LayoutError as error:
            raise LayoutError(
                f"PTOPER record at line {line_number} has a value that does not "
                f"fit its column: {error}"
            ) from error
        records.append(Ptoper(code, day, mw))
    return tuple(records)


def _record_text(record: Ptoper) -> str:
    return f"({record.plant_code}, {record.start_day}, {format_fixed(record.mw)})"


def ptoper_mismatch(
    expected: Sequence[Ptoper], actual: Sequence[Ptoper]
) -> tuple[str, ...]:
    """Describe every record of *actual* that differs from *expected* at 2 decimals.

    Returns:
        One description per differing record and one for a differing record
        count, in file order; empty when the records are equal.
    """
    descriptions = [
        f"PTOPER {position}: expected {_record_text(a)}, found {_record_text(b)}"
        for position, (a, b) in enumerate(zip(expected, actual), start=1)
        if _record_text(a) != _record_text(b)
    ]
    if len(expected) != len(actual):
        descriptions.append(
            f"PTOPER: {len(expected)} records expected, {len(actual)} found"
        )
    return tuple(descriptions)


def _verification_failure(
    read_back: bytes, data: bytes, records: Sequence[Ptoper]
) -> tuple[str, LayoutError | None] | None:
    try:
        found = read_ptoper(read_back)
    except LayoutError as error:
        return f"ptoper.dat read back could not be parsed: {error}", error
    mismatches = ptoper_mismatch(records, found)
    if mismatches:
        more = f" (and {len(mismatches) - 1} more)" if len(mismatches) > 1 else ""
        return mismatches[0] + more, None
    if read_back != data:
        return "the bytes read back differ from the bytes written", None
    return None


def write_ptoper(data: bytes, records: Sequence[Ptoper], path: Path) -> None:
    """Write *data* to *path* atomically, after reading it back and checking it
    against *data* and *records*.

    A file that fails the check is renamed to `ptoper.dat.rejected` beside
    *path*, replacing an earlier one, and *path* is not created.

    Raises:
        LayoutError: the check failed; raised if and only if
            `ptoper.dat.rejected` was left.
        OSError: writing, reading back or renaming failed; no file is left.
    """
    write_verified(
        path, data, lambda read_back: _verification_failure(read_back, data, records)
    )
