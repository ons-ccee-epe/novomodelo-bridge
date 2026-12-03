"""The study horizon of a ``compare newave`` case beside its deck's: the one record
every surface of the comparison reads, stored in the dataset's metadata under
:data:`METADATA_KEY`. The field names and the key are persisted: a one-way contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Self

#: The dataset metadata key holding :meth:`ComparedHorizon.to_dict`.
METADATA_KEY: str = "study_horizon"

_MONTH_NAMES: tuple[str, ...] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


@dataclass(frozen=True)
class ComparedHorizon:
    """The case's study and post-study lengths beside the deck's, in the order they
    are persisted; each month is a ``YYYY-MM`` and stages are 0-based.

    Attributes:
        transition_month: Stage *study_months*, the first month after the case's
            study.
        deck_study_end_month: Stage *deck_study_months* - 1.
        case_end_month: Stage *study_months* + *post_study_months* - 1.
    """

    study_months: int
    deck_study_months: int
    transition_month: str
    deck_study_end_month: str
    post_study_months: int
    deck_post_study_months: int
    case_end_month: str

    def to_dict(self) -> dict[str, object]:
        """JSON-native values only, keys in field order."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """The inverse of :meth:`to_dict`.

        Raises:
            KeyError: *data* lacks a field; nothing defaults.
        """
        values = {field.name: data[field.name] for field in fields(cls)}
        return cls(**values)  # ty: ignore[invalid-argument-type] each value is typed object

    @property
    def is_shortened(self) -> bool:
        """True when the case's study ends before the deck's study does."""
        return self.study_months < self.deck_study_months

    @property
    def post_study_changed(self) -> bool:
        """True when the case's post-study length is not the deck's."""
        return self.post_study_months != self.deck_post_study_months

    @property
    def differs_from_deck(self) -> bool:
        """True when the horizon is resized: shortened, or another post-study length."""
        return self.is_shortened or self.post_study_changed


def month_label(month: str) -> str:
    """``"2030-12"`` as ``"Dec 2030"``, spelled the same on every machine.

    Raises:
        ValueError: *month* is not a ``YYYY-MM`` with a month from 01 to 12.
    """
    year, number = month.split("-")
    index = int(number) - 1
    if not 0 <= index < len(_MONTH_NAMES):
        raise ValueError(f"not a YYYY-MM month: {month!r}")
    return f"{_MONTH_NAMES[index]} {year}"


def compared_horizon_of(metadata: Mapping[str, object]) -> ComparedHorizon | None:
    """The record stored in a dataset's *metadata*; ``None`` when it holds none, as
    a ``compare decomp`` dataset does.

    Raises:
        TypeError: the value under :data:`METADATA_KEY` is not a dict.
        KeyError: the stored record lacks a field.
    """
    if METADATA_KEY not in metadata:
        return None
    stored = metadata[METADATA_KEY]
    if not isinstance(stored, dict):
        raise TypeError(
            f"dataset metadata '{METADATA_KEY}' must be a dict, "
            f"got {type(stored).__name__}"
        )
    return ComparedHorizon.from_dict(stored)
