"""Tests for the source model's ``CORTESH``/``cortes`` readers (``fcf/cortes.py``).

Per H5 (deck-independent unit coverage), every *unit* test in this module
reads no real deck: the header-parse (``read_cortesh``), record-assembly
(``read_cortes``) paths are exercised against synthetic
``Cortesh`` stand-ins and cut files written to ``tmp_path``.
"""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pandas as pd
import pytest

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.decomp.fcf.cortes import (
    CortesHeader,
    CutFamilySummary,
    _build_header,
    cut_month,
    load_cortesh,
    patamar_fractions_at,
    read_cortes,
    read_cortesh,
    read_patamar_fractions,
    required_inflow_lag_depth,
    summarize_cut_families,
)
from tests._fcf_fixtures import (
    consolidated_records,
    cortes_coefficient_count,
    cut_coefficients,
    encode_cut_record,
    make_cut_record,
    make_fake_cortesh,
    pack_boundary_cuts,
    write_cortes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from inewave.newave import Cortesh


def test_build_header_rejects_boundary_stage_outside_individualized_band() -> None:
    """The per-stage gate names the individualized band it rejected against.

    Only the band attributes are needed on the fake: the gate check runs
    before any ``dados_uhes``/plant access, so the raise fires without ever
    touching the rest of the (deliberately absent) ``Cortesh`` surface.
    """

    class _FakeCortesh:
        estagio_individualizado_inicial = 3
        estagio_individualizado_final = 14

    with pytest.raises(ValueError, match=r"\[3, 14\]"):
        _build_header(cast("Cortesh", _FakeCortesh()), boundary_stage=2)


def _hybrid_fake_cortesh_169_plants_10_ficticia() -> Cortesh:
    """A synthetic hybrid ``Cortesh`` (mirrors production ``mar-26-rv2`` shape).

    169 plants total, 10 of them fictitious (indices 5, 12, 20, 33, 47, 58,
    69, 81, 95, 110 — deliberately including 5 and 12 so the non-fictitious
    subset has holes at both), leaving 159 non-fictitious. ``tipo_agregacao_caso
    == 0`` (hybrid) with an individualized band of ``[3, 14]``.
    """
    all_indices = list(range(1, 170))
    ficticia_indices = {5, 12, 20, 33, 47, 58, 69, 81, 95, 110}
    assert len(ficticia_indices) == 10

    class _FakeCortesh:
        tipo_agregacao_caso = 0
        numero_maximo_uhes = 169
        dados_uhes = pd.DataFrame(
            {
                "indice_usina": all_indices,
                "codigo_usina": [index * 1000 for index in all_indices],
                "ficticia": [
                    1 if index in ficticia_indices else 0 for index in all_indices
                ],
            }
        )
        dados_submercados = pd.DataFrame({"codigo_submercado": [1, 2]})
        numero_patamares = 3
        lag_maximo_gnl = 2
        numero_submercados = 2
        tamanho_registro_individualizado = 1500
        estagio_individualizado_inicial = 3
        estagio_individualizado_final = 14
        ultimo_registro_cortes_estagio = pd.DataFrame(
            {
                "tipo_estagio": ["estudo"],
                "estagio": [4],
                "indice_ultimo_corte": [1],
            }
        )

    return cast("Cortesh", _FakeCortesh())


def test_build_header_hybrid_excludes_fictitious_plants() -> None:
    header = _build_header(
        _hybrid_fake_cortesh_169_plants_10_ficticia(),
        boundary_stage=4,
    )

    assert header.n_plants == 159
    assert len(header.plant_codes) == 159
    assert header.individualized is True


def test_build_header_hybrid_tolerates_indice_usina_holes() -> None:
    # Fictitious plants sit at indice_usina 5 and 12 (among others); the
    # non-fictitious subset skips them without raising the old
    # "indice_usina is not a contiguous 1..N range" error.
    header = _build_header(
        _hybrid_fake_cortesh_169_plants_10_ficticia(),
        boundary_stage=4,
    )

    # codigo_usina == indice_usina * 1000, so the excluded fictitious slots'
    # codes (5000, 12000) must be absent from the retained plant_codes, and
    # the retained codes stay in ascending indice_usina slot order.
    assert 5000 not in header.plant_codes
    assert 12000 not in header.plant_codes
    assert list(header.plant_codes) == sorted(header.plant_codes)


def test_read_cortesh_synthetic_preserves_slot_order() -> None:
    class _FakeCortesh:
        tipo_agregacao_caso = 1
        numero_maximo_uhes = 3
        dados_uhes = pd.DataFrame(
            {
                "indice_usina": [1, 2, 3],
                "codigo_usina": [30, 10, 20],
                "ficticia": [0, 0, 0],
            }
        )
        dados_submercados = pd.DataFrame({"codigo_submercado": [1]})
        numero_patamares = 3
        lag_maximo_gnl = 2
        numero_submercados = 1
        tamanho_registro_individualizado = 112
        estagio_individualizado_inicial = 1
        estagio_individualizado_final = 12
        ultimo_registro_cortes_estagio = pd.DataFrame(
            {
                "tipo_estagio": ["estudo"],
                "estagio": [10],
                "indice_ultimo_corte": [1],
            }
        )

    with patch(
        "novomodelo_bridge.decomp.fcf.cortes.Cortesh.read",
        return_value=_FakeCortesh(),
    ):
        header = read_cortesh(Path("unused-cortesh.dat"))

    assert isinstance(header, CortesHeader)
    # Slot order (indice_usina 1,2,3), not sorted by codigo_usina (30,10,20).
    assert header.plant_codes == (30, 10, 20)
    # No fictitious plants in this deck: n_plants/plant_codes equal the full
    # plant set — the fully-individualized, no-fictitious case is
    # regression-safe under the fictitious-exclusion + band-gate rework.
    assert header.n_plants == 3
    assert header.lag_maximo_gnl == 2
    assert header.individualized is True


def _single_cut_archive(
    tmp_path: Path, *, plant_codes: tuple[int, ...], records: dict[int, bytes]
) -> Path:
    path = tmp_path / "cortes.dat"
    write_cortes(
        path,
        records,
        record_size=16 + 8 * cortes_coefficient_count(len(plant_codes)),
        n_positions=len(records),
    )
    return path


def test_read_cortes_rejects_nonzero_sar(tmp_path: Path) -> None:
    path = _single_cut_archive(
        tmp_path,
        plant_codes=_ONE_PLANT,
        records={
            1: encode_cut_record(
                _ONE_PLANT_RECORD_SIZE,
                pointer=0,
                coefficients=cut_coefficients(
                    cortes_coefficient_count(1), rhs=123.0, pi_mx_sar=(7.0,)
                ),
            )
        },
    )

    with pytest.raises(ValueError, match=r"pi_mx_sar_uhe4 = 7\.0"):
        read_cortes(
            path, make_fake_cortesh(_ONE_PLANT, stage_heads={5: 1}), boundary_stage=5
        )


def test_read_cortes_names_the_first_nonzero_sar_from_the_chain_head(
    tmp_path: Path,
) -> None:
    plants = (4, 6)
    record_size = 16 + 8 * cortes_coefficient_count(len(plants))

    def record(pointer: int, sar: tuple[float, float]) -> bytes:
        return encode_cut_record(
            record_size,
            pointer=pointer,
            coefficients=cut_coefficients(
                cortes_coefficient_count(len(plants)), rhs=1.0, pi_mx_sar=sar
            ),
        )

    path = _single_cut_archive(
        tmp_path,
        plant_codes=plants,
        records={1: record(0, (5.0, 0.0)), 2: record(1, (0.0, 3.0))},
    )

    with pytest.raises(ValueError, match=r"pi_mx_sar_uhe6 = 3\.0"):
        read_cortes(
            path, make_fake_cortesh(plants, stage_heads={5: 2}), boundary_stage=5
        )


def test_read_cortes_synthetic_records_and_trailer_stage(tmp_path: Path) -> None:
    qafl_lags = tuple(float(lag) for lag in range(1, 13))
    n_coefficients = cortes_coefficient_count(1)
    records = {
        position: encode_cut_record(
            _ONE_PLANT_RECORD_SIZE,
            pointer=position - 1,
            coefficients=cut_coefficients(n_coefficients, rhs=float(position)),
            deactivation=5 if position == 6 else 0,
        )
        for position in range(1, 7)
    }
    records[7] = encode_cut_record(
        _ONE_PLANT_RECORD_SIZE,
        pointer=6,
        coefficients=cut_coefficients(
            n_coefficients, rhs=100.0, pi_varm=(0.5,), pi_qafl=(qafl_lags,)
        ),
        iteration=3,
        forward_pass_index=2,
    )
    # The trailer: (study_start_month, study_start_year, cut_stage_month,
    # cut_stage_year) in the int32 prefix and an RHS of 0.0.
    records[8] = encode_cut_record(
        _ONE_PLANT_RECORD_SIZE,
        pointer=9,
        iteration=2024,
        forward_pass_index=10,
        deactivation=2024,
        coefficients=(),
    )
    cortes_path = tmp_path / "cortes-010.dat"
    write_cortes(
        cortes_path, records, record_size=_ONE_PLANT_RECORD_SIZE, n_positions=8
    )

    boundary = read_cortes(
        cortes_path,
        make_fake_cortesh(_ONE_PLANT, stage_heads={10: 1}),
        boundary_stage=None,
    )

    # From the partition dates: (cut_stage_year=2024 - ano_inicio_estudo=2024) * 12
    # + cut_stage_month=10 == 10.
    assert boundary.boundary_stage == 10
    assert boundary.cut_id.tolist() == [7, 6, 5, 4, 3, 2, 1]
    assert boundary.rhs.tolist() == [100.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    assert boundary.is_active.tolist() == [True, False, True, True, True, True, True]
    assert boundary.pi_varm[0].tolist() == [0.5]
    assert boundary.pi_qafl[0].tolist() == [list(qafl_lags)]
    assert boundary.iteration[0] == 3
    assert boundary.forward_pass_index[0] == 2


def test_read_cortes_selects_the_blocks_inewave_names(tmp_path: Path) -> None:
    from inewave.newave import Cortes

    # dados_uhes row order; plant 99 is fictitious and indice_usina is permuted,
    # so header slot order (10, 20, 30) differs from block order (30, 10, 20).
    plant_codes, indice_usina, ficticia = (30, 99, 10, 20), (3, 4, 1, 2), (0, 1, 0, 0)
    n_plants, gnl_width, extra = 3, 2 * 2 * 2, 3
    n_coefficients = cortes_coefficient_count(
        n_plants, gnl_width=gnl_width, extra_coefficients=extra
    )
    record_size = 16 + 8 * n_coefficients
    cortesh = make_fake_cortesh(
        plant_codes,
        stage_heads={10: 1},
        numero_submercados=2,
        numero_patamares=2,
        lag_maximo_gnl=2,
        record_size=record_size,
        indice_usina=indice_usina,
        ficticia=ficticia,
    )

    def coefficients(position: int) -> list[float]:
        base = 1000.0 * position
        values = cut_coefficients(
            n_coefficients,
            rhs=base,
            pi_gnl=[base + 1 + slot for slot in range(gnl_width)],
            pi_varm=[base + 100 + block for block in range(n_plants)],
            pi_qafl=[
                [base + 200 + 12 * block + lag for lag in range(12)]
                for block in range(n_plants)
            ],
        )
        tail = n_coefficients - n_plants
        values[tail - extra : tail] = [9e9] * extra
        return values

    records = {
        position: encode_cut_record(
            record_size,
            pointer=position - 1,
            coefficients=coefficients(position),
            iteration=position,
            forward_pass_index=10 + position,
            deactivation=2 if position == 3 else 0,
        )
        for position in range(1, 5)
    }
    records[5] = encode_cut_record(
        record_size,
        pointer=1,
        iteration=2024,
        forward_pass_index=10,
        deactivation=2024,
        coefficients=(),
    )
    path = tmp_path / "cortes-010.dat"
    write_cortes(path, records, record_size=record_size, n_positions=5)

    cuts = read_cortes(path, cortesh)
    frame = Cortes.from_cortesh(str(path), cortesh, por_estagio=True).cortes
    assert frame is not None

    codes = cuts.header.plant_codes
    assert codes == (10, 20, 30)
    assert cuts.cut_id.tolist() == frame["indice_corte"].tolist()
    assert cuts.iteration.tolist() == frame["iteracao_construcao"].tolist()
    assert cuts.forward_pass_index.tolist() == frame["indice_forward"].tolist()
    assert cuts.is_active.tolist() == (frame["iteracao_desativacao"] == 0).tolist()
    assert cuts.rhs.tolist() == frame["rhs"].tolist()
    assert (
        cuts.pi_varm.tolist()
        == frame[[f"pi_varm_uhe{c}" for c in codes]].to_numpy().tolist()
    )
    assert cuts.pi_qafl.tolist() == [
        [[row[f"pi_qafl_uhe{code}_lag{lag}"] for lag in range(1, 13)] for code in codes]
        for _, row in frame.iterrows()
    ]
    gnl_columns = [
        f"pi_gnl_sbm{sbm}_pat{pat}_lag{lag}"
        for sbm in (1, 2)
        for pat in (1, 2)
        for lag in (1, 2)
    ]
    assert cuts.pi_gnl.tolist() == frame[gnl_columns].to_numpy().tolist()


def test_read_cortes_refuses_a_par_order_other_than_twelve(tmp_path: Path) -> None:
    cortesh = make_fake_cortesh(_ONE_PLANT, stage_heads={4: 1}, ordem_maxima_parp=6)
    record_size = int(cortesh.tamanho_registro_individualizado)
    path = tmp_path / "cortes.dat"
    write_cortes(
        path,
        {1: encode_cut_record(record_size, pointer=0, coefficients=(1.0,))},
        record_size=record_size,
        n_positions=1,
    )

    with pytest.raises(UnsupportedSourceError, match="ordem_maxima_parp 6"):
        read_cortes(path, cortesh, boundary_stage=4)


def test_read_cortes_refuses_a_file_of_partial_records(tmp_path: Path) -> None:
    path = tmp_path / "cortes.dat"
    path.write_bytes(bytes(2 * _ONE_PLANT_RECORD_SIZE + 8))

    with pytest.raises(FieldParseError, match="cortes.dat") as raised:
        read_cortes(
            path, make_fake_cortesh(_ONE_PLANT, stage_heads={4: 1}), boundary_stage=4
        )
    assert raised.value.field == "tamanho_registro_individualizado"


def test_summarize_families_empty_records_raises() -> None:
    header = CortesHeader(
        plant_codes=(4,),
        submercado_codes=(1,),
        n_patamares=3,
        lag_maximo_gnl=0,
        n_plants=1,
        individualized=True,
        record_size=32,
        last_cut_record_by_stage=(1,),
    )
    empty = pack_boundary_cuts(header, (), boundary_stage=5)

    with pytest.raises(ValueError, match="no active cuts"):
        summarize_cut_families(empty)


def test_summarize_families_counts_plant_once_across_records() -> None:
    header = CortesHeader(
        plant_codes=(4, 5),
        submercado_codes=(1,),
        n_patamares=3,
        lag_maximo_gnl=1,
        n_plants=2,
        individualized=True,
        record_size=32,
        last_cut_record_by_stage=(1,),
    )
    records = (
        make_cut_record(
            cut_id=1,
            forward_pass_index=1,
            rhs=10.0,
            pi_varm=(1.0, 0.0),
            pi_qafl=((1.0,) + (0.0,) * 11, (0.0,) * 12),
            pi_gnl=(1.0,),
        ),
        make_cut_record(
            cut_id=2,
            forward_pass_index=2,
            rhs=20.0,
            pi_varm=(1.0, 0.0),
            pi_qafl=((1.0,) + (0.0,) * 11, (0.0,) * 12),
            pi_gnl=(1.0,),
        ),
    )
    cuts = pack_boundary_cuts(header, records, boundary_stage=5)

    summary = summarize_cut_families(cuts)

    # Plant 0 is nonzero at lag 1 in both records; counted once, not twice.
    assert summary.storage_nonzero_plants == 1
    assert summary.lag_nonzero_by_depth == (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert summary.gnl_nonzero_slots == 1
    assert summary.rhs_min == 10.0
    assert summary.rhs_max == 20.0


def _summary_with_lag_depths(lag_nonzero_by_depth: tuple[int, ...]) -> CutFamilySummary:
    """A ``CutFamilySummary`` whose only varying field is the lag-depth census."""
    return CutFamilySummary(
        n_active_cuts=1,
        storage_nonzero_plants=0,
        lag_nonzero_by_depth=lag_nonzero_by_depth,
        gnl_nonzero_slots=0,
        rhs_min=0.0,
        rhs_max=0.0,
    )


def test_required_inflow_lag_depth_returns_deepest_nonzero_depth() -> None:
    # Nonzero at calendar-month depths 1 and 3 (0-based indices 0 and 2): the
    # deepest referenced depth is 3, so 3 lag slots must be reserved.
    summary = _summary_with_lag_depths((2, 0, 1) + (0,) * 9)

    assert required_inflow_lag_depth(summary) == 3


def test_required_inflow_lag_depth_full_annual_depth() -> None:
    summary = _summary_with_lag_depths((1,) * 12)

    assert required_inflow_lag_depth(summary) == 12


def test_required_inflow_lag_depth_zero_when_no_lag_terms() -> None:
    # No cut carries a lag coefficient: no slots to reserve.
    summary = _summary_with_lag_depths((0,) * 12)

    assert required_inflow_lag_depth(summary) == 0


def _calendar_cortesh(shares: list[float]) -> Cortesh:
    """The general-data fields ``cut_month``/``read_patamar_fractions`` read."""

    class _FakeCalendarCortesh:
        ano_inicio_estudo = 2025
        numero_patamares = 2
        duracoes_patamares = shares

    return cast("Cortesh", _FakeCalendarCortesh())


def test_cut_month_counts_months_from_the_study_start_january() -> None:
    cortesh = _calendar_cortesh([])

    assert cut_month(cortesh, 1) == (2025, 1)
    assert cut_month(cortesh, 16) == (2026, 4)
    assert cut_month(cortesh, 24) == (2026, 12)


def test_read_patamar_fractions_is_month_major_from_the_study_start() -> None:
    shares = [0.5, 0.5] * 12 + [0.25, 0.75, 0.4, 0.6]

    fractions = read_patamar_fractions(_calendar_cortesh(shares))

    assert len(fractions) == 14
    assert fractions[(2025, 12)] == (0.5, 0.5)
    assert fractions[(2026, 1)] == (0.25, 0.75)
    assert fractions[(2026, 2)] == (0.4, 0.6)


_ONE_PLANT = (4,)
_ONE_PLANT_RECORD_SIZE = 16 + 8 * cortes_coefficient_count(len(_ONE_PLANT))


def _stage_cut(stage: int, k: int) -> list[float]:
    """The ``k``-th cut of ``stage``: an RHS naming both, and ``pi_varm = k``."""
    return cut_coefficients(
        cortes_coefficient_count(len(_ONE_PLANT)),
        rhs=stage * 1e6 + k + 1,
        pi_varm=(float(k),),
    )


def _consolidated_archive(
    tmp_path: Path, stage_sequence: Sequence[int], *, first_position: int = 1
) -> tuple[Path, Cortesh]:
    """A consolidated ``cortes.dat`` whose stage chains interleave, and its header."""
    records, heads = consolidated_records(
        stage_sequence,
        _ONE_PLANT_RECORD_SIZE,
        _stage_cut,
        first_position=first_position,
    )
    path = tmp_path / "cortes.dat"
    write_cortes(
        path,
        records,
        record_size=_ONE_PLANT_RECORD_SIZE,
        n_positions=first_position - 1 + len(stage_sequence),
    )
    return path, make_fake_cortesh(_ONE_PLANT, stage_heads=heads)


def test_read_cortes_reads_a_consolidated_stage_chain_past_ten_thousand_cuts(
    tmp_path: Path,
) -> None:
    n_cuts = 10_050
    path, cortesh = _consolidated_archive(tmp_path, [4, 5] * n_cuts)

    cuts = read_cortes(path, cortesh, boundary_stage=4)

    assert summarize_cut_families(cuts).n_active_cuts == n_cuts
    assert (cuts.cut_id[0], cuts.cut_id[-1]) == (n_cuts, 1)
    assert (cuts.rhs[0], cuts.rhs[-1]) == (4e6 + n_cuts, 4e6 + 1)
    assert (cuts.iteration[0], cuts.iteration[-1]) == (n_cuts, 1)


@pytest.mark.skipif(sys.platform == "win32", reason="the file would not be sparse")
def test_read_cortes_reads_a_consolidated_chain_stored_past_two_gib(
    tmp_path: Path,
) -> None:
    first_position = 2**31 // _ONE_PLANT_RECORD_SIZE + 2
    path, cortesh = _consolidated_archive(
        tmp_path, [4, 5, 4, 5, 4], first_position=first_position
    )
    assert (first_position - 1) * _ONE_PLANT_RECORD_SIZE > 2**31

    cuts = read_cortes(path, cortesh, boundary_stage=4)

    assert cuts.cut_id.tolist() == [3, 2, 1]
    assert cuts.rhs.tolist() == [4e6 + 3, 4e6 + 2, 4e6 + 1]
    assert cuts.pi_varm[:, 0].tolist() == [2.0, 1.0, 0.0]


def test_read_cortes_traced_peak_follows_the_stage_chain_not_the_archive(
    tmp_path: Path,
) -> None:
    path, cortesh = _consolidated_archive(
        tmp_path, [5] * 10_000 + [4] * 3 + [5] * 10_000
    )

    tracemalloc.start()
    try:
        cuts = read_cortes(path, cortesh, boundary_stage=4)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < path.stat().st_size // 8
    assert cuts.rhs.tolist() == [4e6 + 3, 4e6 + 2, 4e6 + 1]


def test_read_cortes_refuses_a_pointer_cycle(tmp_path: Path) -> None:
    path = tmp_path / "cortes.dat"
    write_cortes(
        path,
        {
            position: encode_cut_record(
                _ONE_PLANT_RECORD_SIZE,
                pointer=pointer,
                coefficients=_stage_cut(4, position),
            )
            for position, pointer in ((1, 3), (2, 1), (3, 2))
        },
        record_size=_ONE_PLANT_RECORD_SIZE,
        n_positions=3,
    )

    with pytest.raises(FieldParseError, match="cortes.dat") as raised:
        read_cortes(
            path, make_fake_cortesh(_ONE_PLANT, stage_heads={4: 3}), boundary_stage=4
        )
    assert raised.value.path == str(path)


def test_read_cortes_refuses_a_pointer_outside_the_file(tmp_path: Path) -> None:
    path = tmp_path / "cortes.dat"
    write_cortes(
        path,
        {
            position: encode_cut_record(
                _ONE_PLANT_RECORD_SIZE,
                pointer=pointer,
                coefficients=_stage_cut(4, position),
            )
            for position, pointer in ((1, 0), (2, 99))
        },
        record_size=_ONE_PLANT_RECORD_SIZE,
        n_positions=2,
    )

    with pytest.raises(FieldParseError, match="cortes.dat") as raised:
        read_cortes(
            path, make_fake_cortesh(_ONE_PLANT, stage_heads={4: 2}), boundary_stage=4
        )
    assert raised.value.path == str(path)


@pytest.mark.parametrize(
    "content",
    [b"not a NEWAVE cut header\n", b"\xff" * 4096],
    ids=["short", "undecodable"],
)
@pytest.mark.parametrize(
    "reader",
    [load_cortesh, patamar_fractions_at, read_cortesh],
    ids=["load_cortesh", "patamar_fractions_at", "read_cortesh"],
)
def test_a_file_that_is_no_cut_header_is_refused_with_its_path(
    tmp_path: Path, content: bytes, reader: Callable[[Path], object]
) -> None:
    path = tmp_path / "cortesh.dat"
    path.write_bytes(content)

    with pytest.raises(
        FieldParseError, match=r"^cortesh\.dat cannot be read as a NEWAVE cut header: "
    ) as refused:
        reader(path)

    assert refused.value.path == str(path)
    assert not str(refused.value).endswith("..")
