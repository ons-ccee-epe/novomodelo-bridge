"""Refusal of a deck that declares one entity code more than once.

A converted entity takes its deck code as id, so two declarations of one code
would be two entities under one id.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from novomodelo_bridge.core.errors import FieldParseError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


def refuse_repeated_codes(
    codes: Iterable[int], *, path: str, field: str, entity: str
) -> None:
    """Refuse a file that declares one of *codes* on more than one row.

    Args:
        codes: the code of every row, repeats included.
        field: the record or column that holds the code, as the deck names it.
        entity: what a code identifies ("hydro plant"), for the message.

    Raises:
        FieldParseError: Some code appears more than once; the message lists
            them.
    """
    refuse_found_repeated_codes(
        sorted(code for code, count in Counter(codes).items() if count > 1),
        path=path,
        field=field,
        entity=entity,
    )


def refuse_found_repeated_codes(
    repeated: Sequence[int], *, path: str, field: str, entity: str
) -> None:
    """Refuse a file that declares each of the *repeated* codes more than once.

    For a file whose rows repeat a code on purpose, such as once per level, so
    that the caller finds the repeats itself.

    Args:
        repeated: the codes found repeated, ascending; empty when there are none.
        field: the record or column that holds the code, as the deck names it.
        entity: what a code identifies ("hydro plant"), for the message.

    Raises:
        FieldParseError: *repeated* is not empty; the message lists the codes.
    """
    if repeated:
        raise FieldParseError(
            f"{path} declares the {entity} codes {repeated} more than once in "
            f"{field}. Each code is the id of one {entity} in the converted "
            "case, so the deck can declare it once. Remove the repeated rows "
            f"or give each {entity} its own code.",
            path=path,
            field=field,
        )


def refuse_repeated_stage_records(
    records: Iterable[tuple[int, int, int]], *, path: str, record: str, entity: str
) -> None:
    """Refuse a per-stage record that declares one plant twice.

    The record repeats a plant once per stage it changes on, so a plant is
    declared twice only when its code comes under two subsystems or twice for
    one stage.

    Args:
        records: ``(code, subsystem code, stage)`` of every row.
        record: the record's name, as the deck writes it.
        entity: what a code identifies ("thermal plant"), for the message.

    Raises:
        FieldParseError: Some code is declared under two subsystems or twice
            for one stage; the message lists the codes of each kind.
    """
    rows = list(records)
    subsystems: dict[int, set[int]] = {}
    for code, subsystem, _ in rows:
        subsystems.setdefault(code, set()).add(subsystem)
    split = sorted(code for code, found in subsystems.items() if len(found) > 1)
    twice = sorted(
        {
            code
            for (code, _), count in Counter(
                (code, stage) for code, _, stage in rows
            ).items()
            if count > 1
        }
        - set(split)
    )
    if not split and not twice:
        return
    found: list[str] = []
    if split:
        found.append(f"the {entity} codes {split} under more than one subsystem")
    if twice:
        found.append(f"the {entity} codes {twice} more than once for one stage")
    raise FieldParseError(
        f"{path} declares {' and '.join(found)} in {record}. Each code is the "
        f"id of one {entity} in the converted case, so {record} can give it "
        "one subsystem and one record per stage. Remove the repeated records "
        f"or give each {entity} its own code.",
        path=path,
        field=f"{record} codigo_usina",
    )
