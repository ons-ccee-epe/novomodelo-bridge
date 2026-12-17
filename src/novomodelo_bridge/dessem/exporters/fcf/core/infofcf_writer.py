"""Text serializer for DESSEM's `infofcf.dat`, the fixed-column file beside the FCF.

`format_fixed` and `format_int` are the file's only rounding and width check:
writing, read-back verification and every comparison against the written
numbers go through them, and a value that does not fit its column raises
instead of losing digits.

The rendered file reproduces the one DECODESS writes byte for byte: CRLF line
ends, `& ` (with a space) as the empty comment line, FCFFIX records padded with
spaces to column 144, and a final `&` with no space and no line break.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from cfinterface.components.floatfield import FloatField
from cfinterface.components.integerfield import IntegerField
from cfinterface.components.line import Line
from cfinterface.components.literalfield import LiteralField
from cfinterface.components.register import Register
from cfinterface.files.registerfile import RegisterFile

from novomodelo_bridge.dessem.exporters.fcf.core.layout import (
    LayoutError,
    sync_directory,
    write_durably,
)


def _prefix(label: str | None) -> str:
    return f"{label}: " if label else ""


def format_fixed(value: float, width: int = 10, label: str | None = None) -> str:
    """Return *value* with 2 decimals, `-0.00` written as `0.00`, unpadded.

    Raises:
        LayoutError: *value* is not finite, or its text is wider than *width*.
    """
    if not math.isfinite(value):
        raise LayoutError(
            f"{_prefix(label)}{value!r} is not finite and cannot fill width {width}"
        )
    text = format(value, ".2f")
    if text == "-0.00":
        text = "0.00"
    if len(text) > width:
        raise LayoutError(
            f"{_prefix(label)}{value!r} written as {text!r} exceeds width {width}"
        )
    return text


def format_int(value: int, width: int = 3, label: str | None = None) -> str:
    """Return *value* as decimal text, unpadded.

    Raises:
        LayoutError: *value* is negative, or its text is wider than *width*.
    """
    text = str(value)
    if value < 0:
        raise LayoutError(f"{_prefix(label)}{value!r} is negative (width {width})")
    if len(text) > width:
        raise LayoutError(f"{_prefix(label)}{value!r} exceeds width {width}")
    return text


class Tviag(NamedTuple):
    """A plant with travel time (MAPFCF TVIAG)."""

    code: int


class Sisgnl(NamedTuple):
    """A submarket with GNL thermal plants in the FCF (MAPFCF SISGNL)."""

    submarket: int
    lag: int
    n_blocks: int


class Durpat(NamedTuple):
    """A load block's duration in a future period (MAPFCF DURPAT)."""

    lag: int
    block: int
    hours: float


class Gterf(NamedTuple):
    """A GNL plant's committed generation in a future period (FCFFIX USIT GTERF)."""

    plant_code: int
    lag: int
    block: int
    mw: float


class Benfut(NamedTuple):
    """A submarket's future benefit of residual thermal generation (BENFUT)."""

    submarket: int
    stage: int
    cmo: float


@dataclass(frozen=True)
class InfofcfContent:
    """The records of an `infofcf.dat`, each block in file order.

    Load blocks and stages are 1-based. TVIAG and SISGNL indices are not
    stored: a record's index is its 1-based position in its block.
    """

    tviag: tuple[Tviag, ...]
    sisgnl: tuple[Sisgnl, ...]
    durpat: tuple[Durpat, ...]
    gterf: tuple[Gterf, ...]
    benfut: tuple[Benfut, ...]


class _TviagRegister(Register):
    IDENTIFIER = "MAPFCF  TVIAG"
    IDENTIFIER_DIGITS = 13
    LINE = Line([IntegerField(3, 16), IntegerField(3, 20)])


class _SisgnlRegister(Register):
    IDENTIFIER = "MAPFCF  SISGNL"
    IDENTIFIER_DIGITS = 14
    LINE = Line(
        [
            IntegerField(3, 15),
            IntegerField(3, 19),
            IntegerField(3, 23),
            IntegerField(3, 27),
        ]
    )


class _DurpatRegister(Register):
    IDENTIFIER = "MAPFCF  DURPAT"
    IDENTIFIER_DIGITS = 14
    LINE = Line([IntegerField(3, 15), IntegerField(3, 19), FloatField(10, 24, 2)])


class _FcffixRegister(Register):
    IDENTIFIER = "FCFFIX USIT"
    IDENTIFIER_DIGITS = 11
    LINE = Line(
        [
            IntegerField(3, 14),
            LiteralField(5, 18),
            IntegerField(3, 25),
            IntegerField(3, 29),
            FloatField(10, 33, 2),
            LiteralField(100, 44),
        ]
    )


class _BenfutRegister(Register):
    IDENTIFIER = "BENFUT"
    IDENTIFIER_DIGITS = 6
    LINE = Line([IntegerField(3, 7), IntegerField(3, 11), FloatField(10, 15, 2)])


_GTERF_VARIABLE = "GTERF"
_GTERF_JUSTIFICATION = "Usina termica GNL."

_RULE = "&" + "=" * 75
_EMPTY_COMMENT = "& "
_LAST_LINE = "&"

_TVIAG_HEADER = (
    _RULE,
    "&Usinas com tempo de viagem",
    _EMPTY_COMMENT,
    "&       Mnem    Ind Num",
    "&XXXXX  XXXXXXX XXX XXX",
)
_SISGNL_HEADER = (
    _RULE,
    "&Subsistemas com usinas termicas a GNL na FCF",
    _EMPTY_COMMENT,
    "&       Mnem   Ind Num Nlag Npat",
    "&XXXXX  XXXXXX XXX XXX XXX XXX",
)
_DURPAT_HEADER = (
    _RULE,
    "&Duracoes dos patamares de carga para os periodos futuros na FCF",
    _EMPTY_COMMENT,
    "&       Mnem   Lag Pat    Dur (h)",
    "&XXXXX  XXXXXX XXX XXX  XXXXXXXXXX",
)
_FCFFIX_HEADER = (
    _RULE,
    "& Abatimentos futuros na FCF (GNL)",
    _EMPTY_COMMENT,
    "&      TpEnt IdEnt IdVar lag Pat    Valor        Justificativa",
    "XXXXXX XXXXXX XXX XXXXXX XXX XXX XXXXXXXXXX XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
)
_BENFUT_HEADER = (
    _RULE,
    "& Beneficio futuro da geracao termica residual",
    _EMPTY_COMMENT,
    "&      ss  est CMO medio Decomp",
    "&XXXXX XXX XXX XXXXXXXXXX",
)


def _checked_int(value: int, label: str) -> int:
    format_int(value, label=label)
    return value


def _checked_fixed(value: float, label: str) -> float:
    # FloatField silently drops decimals to fit its width; the width is checked here.
    return float(format_fixed(value, label=label))


def _tviag_registers(records: tuple[Tviag, ...]) -> list[Register]:
    return [
        _TviagRegister(
            data=[
                _checked_int(index, "TVIAG index"),
                _checked_int(r.code, "TVIAG plant code"),
            ]
        )
        for index, r in enumerate(records, start=1)
    ]


def _sisgnl_registers(records: tuple[Sisgnl, ...]) -> list[Register]:
    return [
        _SisgnlRegister(
            data=[
                _checked_int(index, "SISGNL index"),
                _checked_int(r.submarket, "SISGNL submarket"),
                _checked_int(r.lag, "SISGNL lag"),
                _checked_int(r.n_blocks, "SISGNL block count"),
            ]
        )
        for index, r in enumerate(records, start=1)
    ]


def _durpat_registers(records: tuple[Durpat, ...]) -> list[Register]:
    return [
        _DurpatRegister(
            data=[
                _checked_int(r.lag, "DURPAT lag"),
                _checked_int(r.block, "DURPAT block"),
                _checked_fixed(r.hours, "DURPAT hours"),
            ]
        )
        for r in records
    ]


def _fcffix_registers(records: tuple[Gterf, ...]) -> list[Register]:
    return [
        _FcffixRegister(
            data=[
                _checked_int(r.plant_code, "FCFFIX plant code"),
                _GTERF_VARIABLE,
                _checked_int(r.lag, "FCFFIX lag"),
                _checked_int(r.block, "FCFFIX block"),
                _checked_fixed(r.mw, "FCFFIX GTERF value"),
                _GTERF_JUSTIFICATION,
            ]
        )
        for r in records
    ]


def _benfut_registers(records: tuple[Benfut, ...]) -> list[Register]:
    return [
        _BenfutRegister(
            data=[
                _checked_int(r.submarket, "BENFUT submarket"),
                _checked_int(r.stage, "BENFUT stage"),
                _checked_fixed(r.cmo, "BENFUT CMO"),
            ]
        )
        for r in records
    ]


def _register_line(register: Register) -> str:
    buffer = io.StringIO()
    register.write(buffer)
    return buffer.getvalue().removesuffix("\n")


def render_infofcf(content: InfofcfContent) -> bytes:
    """Return the `infofcf.dat` bytes for *content*; a block with no record is
    left out with its header.

    Raises:
        LayoutError: *content* has no record, or a value does not fit its column.
    """
    blocks = (
        (_TVIAG_HEADER, _tviag_registers(content.tviag)),
        (_SISGNL_HEADER, _sisgnl_registers(content.sisgnl)),
        (_DURPAT_HEADER, _durpat_registers(content.durpat)),
        (_FCFFIX_HEADER, _fcffix_registers(content.gterf)),
        (_BENFUT_HEADER, _benfut_registers(content.benfut)),
    )
    lines: list[str] = []
    for header, registers in blocks:
        if registers:
            lines += [*header, *map(_register_line, registers), _EMPTY_COMMENT]
    if not lines:
        raise LayoutError("infofcf.dat has no record")
    lines[-1] = _LAST_LINE
    return "\r\n".join(lines).encode("ascii")


class _InfofcfFile(RegisterFile):
    REGISTERS = [
        _TviagRegister,
        _SisgnlRegister,
        _DurpatRegister,
        _FcffixRegister,
        _BenfutRegister,
    ]


def _fields(register: Register, name: str, line_number: int) -> list[Any]:
    values = register.data
    if any(value is None for value in values):
        raise LayoutError(
            f"{name} record at line {line_number} has a field that cannot be read"
        )
    return values


def _check_index(index: int, expected: int, name: str, line_number: int) -> None:
    if index != expected:
        raise LayoutError(
            f"{name} record at line {line_number} has index {index}, "
            f"expected {expected}"
        )


def _check_literal(text: str, expected: str, label: str, line_number: int) -> None:
    if text != expected:
        raise LayoutError(
            f"FCFFIX record at line {line_number} has {label} {text!r}, "
            f"expected {expected!r}"
        )


def _check_fits(value: float, name: str, label: str, line_number: int) -> None:
    try:
        format_fixed(value, label=label)
    except LayoutError as error:
        raise LayoutError(
            f"{name} record at line {line_number} has a value that does not fit "
            f"its column: {error}"
        ) from error


def read_infofcf(data: bytes) -> InfofcfContent:
    """Return the records of the `infofcf.dat` in *data*; comment and mask
    lines are skipped, and lines may end in CRLF or LF and carry trailing
    spaces.

    Raises:
        LayoutError: *data* is not ASCII, a field cannot be read, a TVIAG or
            SISGNL index is not its 1-based position in its block, an FCFFIX
            literal differs from the GTERF variable and its justification, or a
            value is not finite or does not fit its column at 2 decimals.
    """
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as error:
        raise LayoutError(f"infofcf.dat is not ASCII: {error}") from error
    try:
        registers = list(_InfofcfFile.read(text).data)
    # cfinterface documents no exception types, and callers handle only LayoutError.
    except Exception as error:
        raise LayoutError(f"infofcf.dat could not be read: {error}") from error

    tviag: list[Tviag] = []
    sisgnl: list[Sisgnl] = []
    durpat: list[Durpat] = []
    gterf: list[Gterf] = []
    benfut: list[Benfut] = []
    # cfinterface puts an empty root register before the first line, so the
    # list index is the 1-based line number.
    for line_number, register in enumerate(registers):
        match register:
            case _TviagRegister():
                index, code = _fields(register, "TVIAG", line_number)
                _check_index(index, len(tviag) + 1, "TVIAG", line_number)
                tviag.append(Tviag(code))
            case _SisgnlRegister():
                index, submarket, lag, n_blocks = _fields(
                    register, "SISGNL", line_number
                )
                _check_index(index, len(sisgnl) + 1, "SISGNL", line_number)
                sisgnl.append(Sisgnl(submarket, lag, n_blocks))
            case _DurpatRegister():
                lag, block, hours = _fields(register, "DURPAT", line_number)
                _check_fits(hours, "DURPAT", "hours", line_number)
                durpat.append(Durpat(lag, block, hours))
            case _FcffixRegister():
                plant_code, variable, lag, block, mw, justification = _fields(
                    register, "FCFFIX", line_number
                )
                _check_literal(variable, _GTERF_VARIABLE, "variable", line_number)
                _check_literal(
                    justification, _GTERF_JUSTIFICATION, "justification", line_number
                )
                _check_fits(mw, "FCFFIX", "GTERF value", line_number)
                gterf.append(Gterf(plant_code, lag, block, mw))
            case _BenfutRegister():
                submarket, stage, cmo = _fields(register, "BENFUT", line_number)
                _check_fits(cmo, "BENFUT", "CMO", line_number)
                benfut.append(Benfut(submarket, stage, cmo))
    return InfofcfContent(
        tviag=tuple(tviag),
        sisgnl=tuple(sisgnl),
        durpat=tuple(durpat),
        gterf=tuple(gterf),
        benfut=tuple(benfut),
    )


_RECORD_BLOCKS = (
    ("TVIAG", "tviag"),
    ("SISGNL", "sisgnl"),
    ("DURPAT", "durpat"),
    ("FCFFIX", "gterf"),
    ("BENFUT", "benfut"),
)


def _field_texts(expected: tuple[Any, ...], actual: tuple[Any, ...]) -> tuple[str, str]:
    expected_texts: list[str] = []
    actual_texts: list[str] = []
    for a, b in zip(expected, actual, strict=True):
        # Per field, not per value: an int given for a float field still
        # compares to the float read back.
        if isinstance(a, float) or isinstance(b, float):
            expected_texts.append(format_fixed(a))
            actual_texts.append(format_fixed(b))
        else:
            expected_texts.append(str(a))
            actual_texts.append(str(b))
    return f"({', '.join(expected_texts)})", f"({', '.join(actual_texts)})"


def content_mismatch(
    expected: InfofcfContent, actual: InfofcfContent
) -> tuple[str, ...]:
    """Describe every record of *actual* that differs from *expected* at 2 decimals.

    Returns:
        One description per differing record and per block whose record count
        differs, in file order; empty when the contents are equal.
    """
    descriptions: list[str] = []
    for label, attribute in _RECORD_BLOCKS:
        expected_records = getattr(expected, attribute)
        actual_records = getattr(actual, attribute)
        for position, (a, b) in enumerate(
            zip(expected_records, actual_records), start=1
        ):
            expected_text, actual_text = _field_texts(a, b)
            if expected_text != actual_text:
                descriptions.append(
                    f"{label} {position}: expected {expected_text}, found {actual_text}"
                )
        if len(expected_records) != len(actual_records):
            descriptions.append(
                f"{label}: {len(expected_records)} records expected, "
                f"{len(actual_records)} found"
            )
    return tuple(descriptions)


def _verification_failure(
    read_back: bytes, data: bytes, content: InfofcfContent
) -> tuple[str, LayoutError | None] | None:
    try:
        found = read_infofcf(read_back)
    except LayoutError as error:
        return f"infofcf.dat read back could not be parsed: {error}", error
    mismatches = content_mismatch(content, found)
    if mismatches:
        more = f" (and {len(mismatches) - 1} more)" if len(mismatches) > 1 else ""
        return mismatches[0] + more, None
    if read_back != data:
        return "the bytes read back differ from the bytes written", None
    return None


def write_infofcf(data: bytes, content: InfofcfContent, path: Path) -> None:
    """Write *data* to *path* atomically, after reading it back and checking it
    against *data* and *content*.

    A file that fails the check is renamed to `infofcf.dat.rejected` beside
    *path*, replacing an earlier one, and *path* is not created.

    Raises:
        LayoutError: the check failed; raised if and only if
            `infofcf.dat.rejected` was left.
        OSError: writing, reading back or renaming failed; no file is left.
    """
    temporary = path.with_name(path.name + ".partial")
    try:
        write_durably(temporary, data)
        read_back = temporary.read_bytes()
        failure = _verification_failure(read_back, data, content)
        if failure is None:
            os.replace(temporary, path)
            sync_directory(path.parent)
            return
        os.replace(temporary, path.with_name(path.name + ".rejected"))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    description, cause = failure
    raise LayoutError(f"{description}; kept as infofcf.dat.rejected") from cause
