"""Tests for the DECOMP dead-volume filling reader (``decomp/filling.py``).

Tier 1 -- pure Python over ``UH``, ``VM`` and ``DF`` excerpts read by idecomp
and a synthetic cadastro. The literal excerpt lines were measured on idecomp
1.21.0; their columns matter.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.core.tolerances import relative_tolerance
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR
from novomodelo_bridge.decomp.converters.cadastro.effective import EffectiveCadastro
from novomodelo_bridge.decomp.filling import (
    DeckFilling,
    FillingPlant,
    NonFillingPlant,
    entry_stage_id,
    filling_shortfall,
    read_filling,
)
from tests.conftest import make_decomp_case, make_decomp_files

if TYPE_CHECKING:
    from collections.abc import Sequence

    from novomodelo_bridge.decomp.case import DecompCase

_RANGES = {
    1: (100.0, 300.0),
    2: (100.0, 300.0),
    3: (50.0, 200.0),
    5: (10.0, 100.0),
    6: (80.0, 200.0),
}
_PLANT_1 = "UH    1  10                                  3          60."
_EXCERPT = (
    _PLANT_1,
    "UH    2  10                                  2         120.",
    "UH    3  10                                  2          10.",
    "UH    5  10          50.",
    "UH    6  10                                  9          40.",
    "VM    1    50.  50.  50.",
    "DF    1    10.       12.",
    "VM    5    30.",
    "DF    2     5.",
    "VM    6    20.  20.  20.  20.",
)


def _uh(
    code: int,
    *,
    initial_volume: float | None = None,
    stage: int | None = None,
    dead_volume: float | None = None,
) -> str:
    line = f"UH {code:>4}  10"
    if initial_volume is not None:
        line = line.ljust(14) + f"{initial_volume:>9.0f}."
    line = line.ljust(44) + ("  " if stage is None else f"{stage:>2}")
    return line.ljust(49) + ("" if dead_volume is None else f"{dead_volume:>9.0f}.")


def _record(register: str, code: int, values: Sequence[float | None]) -> str:
    fields = ("     " if v is None else f"{v:>5.1f}" for v in values)
    return f"{register}  {code:>3}  " + "".join(fields)


def _effective(n_stages: int = 4) -> EffectiveCadastro:
    hidr = pd.DataFrame(
        {
            "volume_minimo": [low for low, _ in _RANGES.values()],
            "volume_maximo": [high for _, high in _RANGES.values()],
            "tipo_regulacao": "M",
        },
        index=list(_RANGES),
    )
    return EffectiveCadastro(base=hidr, n_stages=n_stages, stage_varying={})


def _case(tmp_path: Path, lines: Sequence[str]) -> DecompCase:
    path = tmp_path / "dadger.rv0"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return make_decomp_case(
        make_decomp_files(tmp_path, dadger=path), dadger=Dadger.read(str(path))
    )


def _read(tmp_path: Path, lines: Sequence[str], *, n_stages: int = 4) -> DeckFilling:
    return read_filling(_case(tmp_path, lines), _effective(n_stages))


@pytest.mark.parametrize(
    ("field_7", "expected"),
    [
        pytest.param(None, 0, id="blank"),
        pytest.param(float("nan"), 0, id="nan"),
        pytest.param(0.0, 0, id="zero"),
        pytest.param(1.0, 0, id="first-stage"),
        pytest.param(3.0, 2, id="inside"),
        pytest.param(4.0, 3, id="last-stage"),
        pytest.param(9.0, 4, id="past-the-case"),
    ],
)
def test_entry_stage_id_reads_uh_field_7_counted_from_1(
    field_7: float | None, expected: int
) -> None:
    assert entry_stage_id(field_7, 4) == expected


def test_a_plant_below_its_dead_volume_with_vm_rates_fills_until_its_entry(
    tmp_path: Path,
) -> None:
    assert _read(tmp_path, _EXCERPT) == DeckFilling(
        n_stages=4,
        plants=(
            FillingPlant(1, 60.0, 100.0, 2, (50.0, 50.0), (10.0, 0.0)),
            FillingPlant(
                6, 40.0, 80.0, 4, (20.0, 20.0, 20.0, 20.0), (0.0, 0.0, 0.0, 0.0)
            ),
        ),
        full=(NonFillingPlant(2, 120.0, 120.0, 1),),
        unconverted=(NonFillingPlant(3, 10.0, 50.0, 1),),
        unused_records=((2, "DF"), (5, "VM")),
    )


def test_vm_and_df_positions_read_stage_by_stage_up_to_the_entry(
    tmp_path: Path,
) -> None:
    lines = (
        _uh(1, stage=4, dead_volume=60.0),
        _record("VM", 1, [50.0, None, 70.0, 90.0]),
        _record("DF", 1, [None, 5.0, 6.0, 7.0]),
        _uh(3, stage=4, dead_volume=10.0),
        _record("VM", 3, [20.0]),
    )

    assert _read(tmp_path, lines).plants == (
        FillingPlant(1, 60.0, 100.0, 3, (50.0, 0.0, 70.0), (0.0, 5.0, 6.0)),
        FillingPlant(3, 10.0, 50.0, 3, (20.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    )


def test_a_vm_rate_is_kept_as_written(tmp_path: Path) -> None:
    lines = (_uh(1, stage=3, dead_volume=60.0), _record("VM", 1, [-5.0, 0.5]))

    assert _read(tmp_path, lines).plants == (
        FillingPlant(1, 60.0, 100.0, 2, (-5.0, 0.5), (0.0, 0.0)),
    )


def test_a_vm_rate_at_or_after_the_entry_does_not_make_a_plant_fill(
    tmp_path: Path,
) -> None:
    lines = (_uh(3, stage=2, dead_volume=10.0), _record("VM", 3, [0.0, 40.0]))

    deck = _read(tmp_path, lines)

    assert deck.plants == ()
    assert deck.unconverted == (NonFillingPlant(3, 10.0, 50.0, 1),)


def test_a_filling_whose_entry_is_past_the_case_enters_at_n_stages(
    tmp_path: Path,
) -> None:
    lines = (
        _uh(1, stage=3, dead_volume=60.0),
        _record("VM", 1, [50.0, 50.0]),
        _uh(6, stage=9, dead_volume=40.0),
        _record("VM", 6, [20.0, 20.0, 20.0, 20.0, 30.0, 30.0]),
    )

    deck = _read(tmp_path, lines)

    assert [p.entry_stage_id for p in deck.plants] == [2, 4]
    assert deck.plants[1].rates_m3s == (20.0, 20.0, 20.0, 20.0)
    assert deck.past_case_codes == (6,)


def test_a_dead_volume_at_or_above_the_minimum_takes_the_non_filling_path(
    tmp_path: Path,
) -> None:
    lines = (
        _uh(1, dead_volume=100.0),
        _uh(2, stage=2, dead_volume=120.0),
        _uh(3, stage=4, dead_volume=250.0),
        _record("VM", 2, [50.0]),
    )

    deck = _read(tmp_path, lines)

    assert deck.plants == ()
    assert deck.unconverted == ()
    assert deck.full == (
        NonFillingPlant(1, 100.0, 100.0, 0),
        NonFillingPlant(2, 120.0, 120.0, 1),
        NonFillingPlant(3, 250.0, 200.0, 3),
    )
    assert deck.unused_records == ((2, "VM"),)


@pytest.mark.parametrize(
    "records",
    [
        pytest.param((), id="no-record"),
        pytest.param((_record("VM", 3, [0.0, 0.0]),), id="all-zero"),
    ],
)
def test_a_plant_below_its_dead_volume_without_vm_rates_is_unconverted(
    tmp_path: Path, records: tuple[str, ...]
) -> None:
    lines = (_uh(3, stage=2, dead_volume=10.0), *records)

    assert _read(tmp_path, lines) == DeckFilling(
        n_stages=4,
        plants=(),
        full=(),
        unconverted=(NonFillingPlant(3, 10.0, 50.0, 1),),
        unused_records=(),
    )


def test_vm_and_df_records_of_no_filling_plant_are_listed_unused(
    tmp_path: Path,
) -> None:
    lines = (
        _uh(5, initial_volume=50.0),
        _uh(2, stage=2, dead_volume=120.0),
        _record("VM", 9, [30.0]),
        _record("DF", 5, [4.0]),
        _record("VM", 5, [30.0]),
        _record("VM", 2, [30.0]),
    )

    assert _read(tmp_path, lines).unused_records == (
        (2, "VM"),
        (5, "DF"),
        (5, "VM"),
        (9, "VM"),
    )


def test_an_nw_plant_with_a_dead_volume_is_not_read_as_filling(
    tmp_path: Path,
) -> None:
    nw_row = _uh(4, dead_volume=30.0).ljust(71) + "NW"
    lines = (nw_row, _record("VM", 4, [15.0]))

    assert _read(tmp_path, lines) == DeckFilling(
        n_stages=4,
        plants=(),
        full=(),
        unconverted=(),
        unused_records=((4, "VM"),),
    )


def test_a_deck_without_dead_volumes_or_vm_records_reads_no_filling(
    tmp_path: Path,
) -> None:
    empty = DeckFilling(
        n_stages=4, plants=(), full=(), unconverted=(), unused_records=()
    )

    assert _read(tmp_path, (_uh(5, initial_volume=50.0),)) == empty
    assert _read(tmp_path, ("VM    1    30.",)).unused_records == ((1, "VM"),)


def test_a_one_row_uh_frame_reads_a_blank_field_7_as_the_first_stage(
    tmp_path: Path,
) -> None:
    deck = _read(tmp_path, (_uh(2, dead_volume=120.0),))

    assert deck.full == (NonFillingPlant(2, 120.0, 120.0, 0),)


@pytest.mark.parametrize(
    "field_7",
    [pytest.param(None, id="blank"), pytest.param(1, id="first-stage")],
)
def test_an_entry_at_stage_0_below_the_dead_volume_is_refused(
    tmp_path: Path, field_7: int | None
) -> None:
    stage = "  " if field_7 is None else f"{field_7:>2}"
    lines = (_PLANT_1[:44] + stage + _PLANT_1[46:], *_EXCERPT[1:])
    case = _case(tmp_path, lines)

    with pytest.raises(FieldParseError, match=r"plant 1\b") as refusal:
        read_filling(case, _effective())

    assert refusal.value.field == "UH field 7"
    assert refusal.value.path == str(case.files.dadger)
    assert "60 hm" in str(refusal.value)
    assert "100 hm" in str(refusal.value)
    assert ("blank" if field_7 is None else "is 1") in str(refusal.value)


@pytest.mark.parametrize("register", ["VM", "DF"])
def test_a_duplicate_vm_or_df_record_is_refused(tmp_path: Path, register: str) -> None:
    case = _case(tmp_path, (*_EXCERPT, _record(register, 1, [30.0])))

    with pytest.raises(FieldParseError, match=r"plant 1\b") as refusal:
        read_filling(case, _effective())

    assert refusal.value.field == f"{register} codigo_usina"
    assert refusal.value.path == str(case.files.dadger)


def test_a_duplicate_record_is_refused_whatever_the_plant(tmp_path: Path) -> None:
    lines = (_record("DF", 9, [3.0]), _record("DF", 9, [4.0]))

    with pytest.raises(FieldParseError) as refusal:
        _read(tmp_path, lines)

    assert refusal.value.field == "DF codigo_usina"


@pytest.mark.parametrize("register", ["VM", "DF"])
class TestReadFillingBlankPlantCode:
    def test_a_vm_or_df_record_with_a_blank_plant_code_is_refused_as_a_field_error(
        self, tmp_path: Path, register: str
    ) -> None:
        case = _case(tmp_path, (*_EXCERPT, f"{register}         50.  50."))

        with pytest.raises(FieldParseError, match=rf"{register} record") as refusal:
            read_filling(case, _effective())

        assert refusal.value.field == f"{register} codigo_usina"
        assert refusal.value.path == str(case.files.dadger)
        assert "dadger.rv0" in str(refusal.value)


_NAMES = {1: "CAMARGOS", 2: "ITUTINGA", 6: "FURNAS"}
_DECK_PATH = Path("dadger.rv2")


def _plant(
    rates: Sequence[float],
    *,
    code: int = 1,
    seed: float = 60.0,
    minimum: float = 120.0,
) -> FillingPlant:
    return FillingPlant(
        code, seed, minimum, len(rates), tuple(rates), (0.0,) * len(rates)
    )


def _shortfall(
    plants: Sequence[FillingPlant], hours: Sequence[float], *, n_stages: int = 3
) -> None:
    deck = DeckFilling(
        n_stages=n_stages,
        plants=tuple(plants),
        full=(),
        unconverted=(),
        unused_records=(),
    )
    filling_shortfall(deck, hours, names=_NAMES, path=_DECK_PATH)


class TestFillingShortfall:
    @pytest.mark.parametrize(
        ("rates", "hours"),
        [
            pytest.param((50.0, 50.0), (168.0, 168.0, 168.0), id="60.48-of-60"),
            pytest.param((100.0, 0.0), (648.0, 168.0, 168.0), id="long-first-stage"),
            pytest.param((100.0, 0.0), (168.0, 648.0, 168.0), id="short-first-stage"),
        ],
    )
    def test_a_filling_that_reaches_its_minimum_by_its_entry_is_accepted(
        self, rates: tuple[float, ...], hours: tuple[float, ...]
    ) -> None:
        _shortfall([_plant(rates)], hours)

    def test_a_filling_short_of_its_minimum_is_refused_naming_the_plant_and_the_remedy(
        self,
    ) -> None:
        with pytest.raises(UnsupportedSourceError) as refusal:
            _shortfall([_plant((40.0, 40.0))], (168.0, 168.0, 168.0))

        message = str(refusal.value)
        assert refusal.value.field == "VM"
        assert refusal.value.path == str(_DECK_PATH)
        for expected in (
            "dadger.rv2",
            "plant 1 (CAMARGOS)",
            "60.0",
            "108.4",
            "120.0",
            "11.6",
            "UH field 7 = 3",
            "raise the VM rates or move UH field 7 later",
        ):
            assert expected in message

    @pytest.mark.parametrize(
        ("gap_in_tolerances", "refused"),
        [pytest.param(0.5, False, id="half"), pytest.param(2.0, True, id="double")],
    )
    def test_a_shortfall_within_the_relative_tolerance_is_accepted(
        self, gap_in_tolerances: float, refused: bool
    ) -> None:
        required = 60.0
        capacity = required - gap_in_tolerances * relative_tolerance(required)
        rate = capacity / (1000.0 * HM3_PER_M3S_HOUR)

        if refused:
            with pytest.raises(UnsupportedSourceError):
                _shortfall([_plant((rate,))], (1000.0, 1.0, 1.0))
        else:
            _shortfall([_plant((rate,))], (1000.0, 1.0, 1.0))

    @pytest.mark.parametrize(
        ("rates", "hours", "refused"),
        [
            pytest.param((30.0, 0.0), (648.0, 168.0, 168.0), False, id="long-stage"),
            pytest.param((30.0, 0.0), (168.0, 648.0, 168.0), True, id="short-stage"),
            pytest.param((0.0, 30.0), (168.0, 648.0, 168.0), False, id="second-stage"),
        ],
    )
    def test_each_rate_is_weighed_by_its_stage_hours(
        self, rates: tuple[float, ...], hours: tuple[float, ...], refused: bool
    ) -> None:
        if refused:
            with pytest.raises(UnsupportedSourceError):
                _shortfall([_plant(rates)], hours)
        else:
            _shortfall([_plant(rates)], hours)

    def test_a_filling_past_the_case_is_not_checked(self) -> None:
        plant = _plant((0.0, 0.0, 0.0, 0.0), seed=10.0, minimum=50.0)

        _shortfall([plant], (168.0, 168.0, 168.0, 648.0), n_stages=4)

    def test_every_short_plant_is_named_in_one_refusal(self) -> None:
        plants = [
            _plant((40.0, 40.0), code=1),
            _plant((90.0, 90.0), code=2),
            _plant((10.0, 10.0), code=6, seed=20.0, minimum=100.0),
        ]

        with pytest.raises(UnsupportedSourceError) as refusal:
            _shortfall(plants, (168.0, 168.0, 168.0))

        message = str(refusal.value)
        assert refusal.value.field == "VM"
        assert message.index("plant 1 (CAMARGOS)") < message.index("plant 6 (FURNAS)")
        assert "ITUTINGA" not in message

    def test_stage_hours_of_another_length_are_an_internal_error(self) -> None:
        with pytest.raises(ValueError, match="stage hours") as raised:
            _shortfall([_plant((40.0, 40.0))], (168.0, 168.0))

        assert type(raised.value) is ValueError
