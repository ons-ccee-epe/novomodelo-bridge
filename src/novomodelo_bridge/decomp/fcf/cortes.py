"""Boundary cut model and ``CORTESH``/``cortes`` readers for the source model.

The source model stores its boundary FCF as a pair of files: a header
(``cortesh.dat``) describing the cut state space — plant index order,
submercados, patamar count, GNL lag depth, and the individualized-vs-
aggregated flag — and a record file (``cortes.dat`` for the consolidated
multi-stage archive, ``cortes-<estagio>.dat`` for a single-stage partition
export; the canonical name is set by the deck's ``FC`` record) carrying the
cut coefficients. ``inewave.newave.Cortesh`` parses the header into
:class:`CortesHeader`, the manifest both :func:`read_cortes` and the mapper
key off.

:func:`read_cortes` reads the boundary stage's records into the columnar
:class:`BoundaryCuts` itself, with the layout ``inewave``'s ``Cortes`` frame
names column for column. A record is ``tamanho_registro_individualizado``
bytes: ``int32[4]`` (the 1-based position of the stage's previous record,
``0`` ending the chain; construction iteration; forward pass; deactivation
iteration, ``0`` while active), then float64
``rhs · PIGTAD(G) · reserved · PIVARM(U) · PIAFL(U·12) · unnamed · PIMX_SAR(U)``
over the non-fictitious plants. ``PIAFL`` is plant-major, lag-minor;
``PIMX_SAR`` is anchored at the record's end, so the unnamed coefficients some
hybrid decks carry before it are skipped.

``Cortesh.STORAGE`` is binary and its ``read`` classmethod accepts a file
path directly (confirmed against both a non-GNL deck,
``example/newave_rodada/cortesh.dat``, and a GNL deck,
``example/decomp-set-24-rv0/cortesh.dat``) — the same ``Cortesh.read(str(path))``
idiom :func:`novomodelo_bridge.decomp.converters.hydro.entity.read_hidr` uses
for ``Hidr.read``, not a decoded-text buffer.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from inewave.newave import Cortesh

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError

if TYPE_CHECKING:
    from io import FileIO
    from pathlib import Path

    from numpy.typing import NDArray

_NONZERO_TOLERANCE = 1e-9

#: Inflow lag depths per plant the cut records must carry, depth 1 first.
_INFLOW_LAGS = 12

#: Cuts per slice of the nonzero scan, bounding its temporaries.
_SCAN_ROWS = 1024

_PREFIX = struct.Struct("<4i")
#: The prefix and the RHS, the bytes a partition trailer is recognised by.
_TRAILER = struct.Struct("<4id")


@dataclass(frozen=True)
class CortesHeader:
    """The ``cortesh.dat`` manifest: cut state-space shape and chain heads.

    ``plant_codes`` is in ``indice_usina`` slot order (the state-slot
    order the cut coefficients are laid out in) — **not** sorted by
    ``codigo_usina``, which would silently permute every coefficient.
    """

    plant_codes: tuple[int, ...]
    submercado_codes: tuple[int, ...]
    n_patamares: int
    lag_maximo_gnl: int
    n_plants: int
    individualized: bool
    record_size: int
    last_cut_record_by_stage: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class BoundaryCuts:
    """The boundary-stage cut family, columnar, its arrays read-only.

    Row ``i`` of every array is cut ``i``, the chain's head first. ``pi_varm``
    is ``(n, U)`` and ``pi_qafl`` ``(n, U, 12)`` (lag depths 1..12) in header
    slot order: column ``j`` belongs to ``header.plant_codes[j]``. ``pi_gnl``
    is ``(n, G)``, submercado-major × patamar × lag over the real submercados
    ``1..cortesh.numero_submercados`` — **not** ``header.submercado_codes``,
    whose fictitious no-market submercado (``NOFICT1``) has no GNL column;
    ``G == 0`` without GNL. ``cut_id`` is the source model's ``indice_corte``,
    ``n`` at the head down to ``1``. Every cut is carried, active or not;
    deactivated-cut filtering is the writer's concern, not the reader's.
    """

    header: CortesHeader
    boundary_stage: int
    cut_id: NDArray[np.int64]
    iteration: NDArray[np.int64]
    forward_pass_index: NDArray[np.int64]
    is_active: NDArray[np.bool_]
    rhs: NDArray[np.float64]
    pi_varm: NDArray[np.float64]
    pi_qafl: NDArray[np.float64]
    pi_gnl: NDArray[np.float64]

    def __post_init__(self) -> None:
        for array in (
            self.cut_id,
            self.iteration,
            self.forward_pass_index,
            self.is_active,
            self.rhs,
            self.pi_varm,
            self.pi_qafl,
            self.pi_gnl,
        ):
            array.flags.writeable = False

    def __len__(self) -> int:
        return len(self.rhs)


@dataclass(frozen=True)
class CutFamilySummary:
    """Which cut coefficient families are live in a :class:`BoundaryCuts`.

    A triage over every cut, active or not: which plants carry a nonzero
    storage or inflow-lag coefficient, which GNL slots are live, and the
    RHS coefficient scale. Plain data — no logging, no
    :class:`~novomodelo_bridge.core.diagnostics.Diagnostic` — so it stays reusable
    both as a self-check and as diagnostic input.
    """

    n_active_cuts: int
    storage_nonzero_plants: int
    lag_nonzero_by_depth: tuple[int, ...]
    gnl_nonzero_slots: int
    rhs_min: float
    rhs_max: float


def summarize_cut_families(cuts: BoundaryCuts) -> CutFamilySummary:
    """Triage which cut coefficient families are nonzero in ``cuts``.

    Scans every cut, active or not: per plant, whether ``pi_varm`` is ever
    nonzero; per (plant, lag depth 1..12), whether ``pi_qafl`` is; per GNL
    slot, whether ``pi_gnl`` is — each a plant-level (or slot-level) OR across
    cuts, never a per-cut sum. ``rhs_min``/``rhs_max`` track the RHS
    coefficient scale.

    Raises ``ValueError`` if ``cuts`` is empty — a boundary with no cuts is a
    read error, not an empty-but-valid state.
    """
    if not len(cuts):
        raise ValueError(
            f"BoundaryCuts for stage {cuts.boundary_stage} has no active cuts"
        )

    storage_nonzero = np.zeros(cuts.pi_varm.shape[1], dtype=bool)
    lag_nonzero = np.zeros(cuts.pi_qafl.shape[1:], dtype=bool)
    gnl_nonzero = np.zeros(cuts.pi_gnl.shape[1], dtype=bool)
    for start in range(0, len(cuts), _SCAN_ROWS):
        rows = slice(start, start + _SCAN_ROWS)
        storage_nonzero |= (np.abs(cuts.pi_varm[rows]) > _NONZERO_TOLERANCE).any(axis=0)
        lag_nonzero |= (np.abs(cuts.pi_qafl[rows]) > _NONZERO_TOLERANCE).any(axis=0)
        gnl_nonzero |= (np.abs(cuts.pi_gnl[rows]) > _NONZERO_TOLERANCE).any(axis=0)
    rhs = cuts.rhs.tolist()

    return CutFamilySummary(
        n_active_cuts=len(cuts),
        storage_nonzero_plants=int(storage_nonzero.sum()),
        lag_nonzero_by_depth=tuple(int(count) for count in lag_nonzero.sum(axis=0)),
        gnl_nonzero_slots=int(gnl_nonzero.sum()),
        rhs_min=min(rhs),
        rhs_max=max(rhs),
    )


def required_inflow_lag_depth(summary: CutFamilySummary) -> int:
    """The deepest inflow-lag depth any boundary cut references, ``1``-based.

    The boundary cuts price inflow-lag state only out to the deepest lag with a
    nonzero ``pi_qafl`` coefficient (``summary.lag_nonzero_by_depth[d-1] > 0``
    for calendar-month depth ``d`` in ``1..12``). That depth is exactly the
    number of ``HydroInflowLag`` slots novomodelo must reserve so the terminal
    boundary cut can price its conditioning history — the bridge-side equivalent
    of novomodelo's ``boundary_cut_lag_depth`` (which reads the same quantity off the
    written manifest at load).

    Declared to ``novomodelo.write_policy_checkpoint`` so the writer reserves that many
    canonical ``HydroInflowLag`` slots in the checkpoint: a DECOMP case has no
    PAR(p) model for novomodelo to infer the depth from, so the depth must be carried
    in the boundary checkpoint itself (novomodelo's programmatic inflow-lag-depth
    bootstrap via ``write_policy_checkpoint(inflow_lag_depth=N)``).
    It is not written to ``config.json``, which has no such field.

    Returns ``0`` when no cut carries a nonzero lag coefficient — the boundary
    prices no inflow-lag state, so no slots need reserving.
    """
    return max(
        (
            depth
            for depth, count in enumerate(summary.lag_nonzero_by_depth, start=1)
            if count > 0
        ),
        default=0,
    )


def cut_month(cortesh: Cortesh, boundary_stage: int) -> tuple[int, int]:
    """The calendar ``(year, month)`` of the cut stage.

    ``boundary_stage`` counts months from January of ``ano_inicio_estudo``
    (:func:`read_cortes`); the cut's inflow-lag depth 1 is this month itself.
    """
    year_offset, month_index = divmod(boundary_stage - 1, 12)
    return int(cortesh.ano_inicio_estudo) + year_offset, month_index + 1


def read_patamar_fractions(
    cortesh: Cortesh,
) -> dict[tuple[int, int], tuple[float, ...]]:
    """The source model's patamar duration shares per calendar ``(year, month)``.

    ``cortesh.dat``'s general-data record lays them out month-major, patamar
    inner, from January of ``ano_inicio_estudo``; each month's shares sum to 1.
    """
    values = [float(v) for v in cortesh.duracoes_patamares]
    n_patamares = int(cortesh.numero_patamares)
    first_year = int(cortesh.ano_inicio_estudo)
    fractions: dict[tuple[int, int], tuple[float, ...]] = {}
    for index in range(len(values) // n_patamares):
        year_offset, month_index = divmod(index, 12)
        fractions[(first_year + year_offset, month_index + 1)] = tuple(
            values[index * n_patamares : (index + 1) * n_patamares]
        )
    return fractions


def load_cortesh(path: Path) -> Cortesh:
    """Read ``cortesh.dat`` with inewave.

    Raises:
        FieldParseError: the file is not a NEWAVE cut header.
    """
    # inewave raises a bare ValueError on a short file and cfinterface an
    # EncodingWarning on a long one it cannot decode.
    try:
        return Cortesh.read(str(path))
    except (ValueError, EncodingWarning) as exc:
        reason = str(exc).rstrip(".")
        raise FieldParseError(
            f"cortesh.dat cannot be read as a NEWAVE cut header: {reason}.",
            path=str(path),
        ) from exc


def patamar_fractions_at(
    path: Path | None,
) -> dict[tuple[int, int], tuple[float, ...]] | None:
    """:func:`read_patamar_fractions` of the ``cortesh.dat`` at *path*;
    ``None`` without one.

    Raises:
        FieldParseError: the file is not a NEWAVE cut header.
    """
    return None if path is None else read_patamar_fractions(load_cortesh(path))


def read_cortesh(path: Path) -> CortesHeader:
    """Read ``cortesh.dat`` into a :class:`CortesHeader`.

    Resolves the deck's own individualized boundary stage
    (``estagio_individualizado_inicial``) to drive :func:`_build_header`'s
    per-stage gate for this standalone read. A production deck for the
    source model is routinely **hybrid** (``tipo_agregacao_caso == 0``):
    aggregated stages up to some point, individualized (plant-space) stages
    after it — this reader accepts both that shape and a fully-
    individualized deck (``tipo_agregacao_caso == 1``), and excludes
    fictitious (accounting-only) plants from the returned
    ``n_plants``/``plant_codes``.

    Raises ``FieldParseError`` if the file is not a NEWAVE cut header, and
    ``ValueError`` if the deck's own ``estagio_individualizado_inicial``
    stage is not itself within the declared individualized band (not
    expected from a valid deck; defensive), or if the retained
    non-fictitious ``indice_usina`` values are not unique and within
    ``1..numero_maximo_uhes``.
    """
    cortesh = load_cortesh(path)
    return _build_header(
        cortesh, boundary_stage=cortesh.estagio_individualizado_inicial
    )


def _build_header(cortesh: Cortesh, *, boundary_stage: int) -> CortesHeader:
    """Build a :class:`CortesHeader` from an already-loaded ``Cortesh``.

    Gates on whether ``boundary_stage`` itself is individualized rather than
    on the deck's overall aggregation mode: accepts both a fully-
    individualized deck (``tipo_agregacao_caso == 1``) and a hybrid deck
    (``tipo_agregacao_caso == 0``) whose ``boundary_stage`` falls inside the
    declared individualized band (``estagio_individualizado_inicial``..
    ``estagio_individualizado_final``) — a production deck for the source
    model routinely runs aggregated stages up to some point and
    individualized (plant-space, real boundary-cut coefficients) stages
    after it.

    Fictitious (accounting-only) plants in ``dados_uhes`` carry no cut
    columns in the record file, so they are excluded from
    ``n_plants``/``plant_codes``; the non-fictitious subset legitimately
    has holes in the deck-wide ``1..numero_maximo_uhes`` ``indice_usina``
    range (contiguity holds only over *all* plants, not the non-fictitious
    subset).

    Shared by :func:`read_cortesh` (which loads the file itself and
    resolves the deck's own individualized boundary stage) and
    :func:`read_cortes` (which passes its resolved boundary stage — derived
    from the partition dates or caller-supplied — and also resolves the consolidated
    archive's global chain-head index).
    """
    band_start = cortesh.estagio_individualizado_inicial
    band_end = cortesh.estagio_individualizado_final
    if not (band_start <= boundary_stage <= band_end):
        raise ValueError(
            f"boundary_stage {boundary_stage} is outside the individualized "
            f"band [{band_start}, {band_end}]; the importer only reads "
            "plant-space cuts at an individualized boundary stage"
        )

    n_max_plants = cortesh.numero_maximo_uhes
    uhes = cortesh.dados_uhes[cortesh.dados_uhes["ficticia"] == 0].sort_values(
        "indice_usina"
    )
    indices = [int(value) for value in uhes["indice_usina"]]
    n_plants = len(indices)
    if len(set(indices)) != n_plants or any(
        not (1 <= index <= n_max_plants) for index in indices
    ):
        raise ValueError(
            "non-fictitious indice_usina values are not unique and within "
            f"1..{n_max_plants}: {indices}"
        )
    plant_codes = tuple(int(code) for code in uhes["codigo_usina"])

    submercado_codes = tuple(
        int(code) for code in cortesh.dados_submercados["codigo_submercado"]
    )
    last_cut_record_by_stage = tuple(
        int(value)
        for value in cortesh.ultimo_registro_cortes_estagio["indice_ultimo_corte"]
    )

    return CortesHeader(
        plant_codes=plant_codes,
        submercado_codes=submercado_codes,
        n_patamares=cortesh.numero_patamares,
        lag_maximo_gnl=cortesh.lag_maximo_gnl,
        n_plants=n_plants,
        individualized=True,
        record_size=cortesh.tamanho_registro_individualizado,
        last_cut_record_by_stage=last_cut_record_by_stage,
    )


def _resolve_global_chain_head(cortesh: Cortesh, boundary_stage: int) -> int:
    """Resolve the consolidated archive's chain-head index for ``boundary_stage``.

    Looks up the ``(tipo_estagio == "estudo", estagio == boundary_stage)``
    row of ``cortesh.ultimo_registro_cortes_estagio``.
    """
    urce = cortesh.ultimo_registro_cortes_estagio
    matches = urce[
        (urce["tipo_estagio"] == "estudo") & (urce["estagio"] == boundary_stage)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one 'estudo' row for estagio={boundary_stage} in "
            f"cortesh.ultimo_registro_cortes_estagio, found {len(matches)}"
        )
    return int(matches["indice_ultimo_corte"].iloc[0])


@dataclass(frozen=True)
class _RecordLayout:
    """Where the named blocks sit in a record's float64 block, by header slot.

    ``varm`` and ``sar`` are ``(U,)`` and ``qafl`` ``(U, 12)`` indices, column
    ``j`` for ``header.plant_codes[j]``; the GNL block is ``1..gnl_width``.
    """

    n_coefficients: int
    gnl_width: int
    varm: NDArray[np.intp]
    qafl: NDArray[np.intp]
    sar: NDArray[np.intp]


def _record_layout(
    cortesh: Cortesh, header: CortesHeader, record_size: int
) -> _RecordLayout:
    """Locate each named block of an individualized record.

    The plant blocks run in ``dados_uhes`` row order of the non-fictitious
    plants, as ``inewave``'s ``Cortes.from_cortesh`` names them, while
    ``header.plant_codes`` is in ``indice_usina`` order: each header slot is
    matched to its block position by plant code, never by rank.

    Raises ``UnsupportedSourceError`` for a PAR(p) order other than 12, and
    ``FieldParseError`` for a plant code given twice or a record too short for
    the header's dimensions.
    """
    order = int(cortesh.ordem_maxima_parp())
    if order != _INFLOW_LAGS:
        raise UnsupportedSourceError(
            f"cortesh.dat gives ordem_maxima_parp {order}, so each cut record "
            f"carries {order} inflow lags per plant; boundary cuts with other "
            f"than {_INFLOW_LAGS} lags per plant are not converted yet.",
            field="ordem_maxima_parp",
        )
    uhes = cortesh.dados_uhes
    codes = [int(code) for code in uhes.loc[uhes["ficticia"] == 0, "codigo_usina"]]
    block_of = {code: position for position, code in enumerate(codes)}
    if len(block_of) != len(codes):
        raise FieldParseError(
            "cortesh.dat gives the same codigo_usina to more than one "
            f"non-fictitious plant: {codes}",
            field="codigo_usina",
        )
    n_coefficients = (record_size - _PREFIX.size) // 8
    gnl_width = (
        int(cortesh.numero_submercados)
        * int(header.n_patamares)
        * int(header.lag_maximo_gnl)
    )
    varm_start = 2 + gnl_width
    qafl_start = varm_start + len(codes)
    sar_start = n_coefficients - len(codes)
    if sar_start < qafl_start + len(codes) * _INFLOW_LAGS:
        raise FieldParseError(
            f"cortesh.dat gives cut records of {record_size} bytes, too short "
            f"for the {qafl_start + len(codes) * (_INFLOW_LAGS + 1)} "
            "coefficients its plants, submercados, patamares and GNL lags take.",
            field="tamanho_registro_individualizado",
        )
    blocks = np.array([block_of[code] for code in header.plant_codes], dtype=np.intp)
    return _RecordLayout(
        n_coefficients=n_coefficients,
        gnl_width=gnl_width,
        varm=varm_start + blocks,
        qafl=qafl_start
        + blocks[:, np.newaxis] * _INFLOW_LAGS
        + np.arange(_INFLOW_LAGS),
        sar=sar_start + blocks,
    )


def _read_exact(stream: FileIO, buffer: bytearray, cortes_path: Path) -> None:
    """Fill ``buffer`` from ``stream``'s position; a short read is a malformed file."""
    if stream.readinto(buffer) != len(buffer):
        raise FieldParseError(
            f"{cortes_path.name} ended inside a cut record.",
            path=str(cortes_path),
        )


def _partition_dates(
    stream: FileIO, cortes_path: Path, n_positions: int, record_size: int
) -> tuple[int, int, int, int] | None:
    """A partition's ``(study month, study year, cut-stage month, cut-stage year)``.

    A partition export ends in a trailer, not a cut: a record whose RHS is
    ``0.0`` and whose four int32 are those dates. The consolidated archive ends
    in a real cut, whose RHS is never zero, and yields ``None``.
    """
    stream.seek((n_positions - 1) * record_size)
    trailer = bytearray(_TRAILER.size)
    _read_exact(stream, trailer, cortes_path)
    study_month, study_year, stage_month, stage_year, rhs = _TRAILER.unpack(trailer)
    if rhs != 0.0:
        return None
    return study_month, study_year, stage_month, stage_year


def _walk_chain(
    stream: FileIO,
    cortes_path: Path,
    *,
    head: int,
    n_records: int,
    record_size: int,
) -> tuple[list[int], bytes]:
    """The chain's record positions, head first, and their int32 prefixes.

    Reads only each record's prefix. The chain is bounded by the ``n_records``
    cut records the file holds, never by a fixed count: a longer chain revisits
    a record, so its pointers cycle.
    """
    positions: list[int] = []
    prefixes = bytearray()
    prefix = bytearray(_PREFIX.size)
    position = head
    while position != 0 or not positions:
        if not 1 <= position <= n_records:
            source = f"record {positions[-1]}" if positions else "the chain head"
            raise FieldParseError(
                f"{cortes_path.name}: {source} points to record {position}, "
                f"outside the file's cut records 1..{n_records}.",
                path=str(cortes_path),
                field="cut record pointer",
            )
        if len(positions) == n_records:
            raise FieldParseError(
                f"{cortes_path.name}: the cut chain from record {head} runs past "
                f"the file's {n_records} cut records, so its pointers cycle.",
                path=str(cortes_path),
                field="cut record pointer",
            )
        stream.seek((position - 1) * record_size)
        _read_exact(stream, prefix, cortes_path)
        positions.append(position)
        prefixes += prefix
        position = _PREFIX.unpack(prefix)[0]
    return positions, bytes(prefixes)


def _read_chain(
    stream: FileIO,
    cortes_path: Path,
    *,
    header: CortesHeader,
    layout: _RecordLayout,
    boundary_stage: int,
    positions: list[int],
    prefixes: bytes,
    record_size: int,
) -> BoundaryCuts:
    """Read each chain record's float64 block into :class:`BoundaryCuts` columns.

    Records are read in file order, not chain order: a partition's chain runs
    backwards through the file, which defeats the kernel's read-ahead.

    Raises ``ValueError`` naming the first nonzero ``pi_mx_sar`` coefficient,
    cut by cut in chain order then plant by plant: the importer never maps the
    risk-aversion-surface (SAR) block, so a nonzero value means the layout
    behind the named blocks is violated and must surface, not be dropped.
    """
    n_cuts = len(positions)
    rhs = np.empty(n_cuts)
    pi_gnl = np.empty((n_cuts, layout.gnl_width))
    pi_varm = np.empty((n_cuts, header.n_plants))
    pi_qafl = np.empty((n_cuts, header.n_plants, _INFLOW_LAGS))
    block = bytearray(8 * layout.n_coefficients)
    row = np.frombuffer(block, dtype="<f8")
    sar_offender: tuple[int, int, float] | None = None
    for index in sorted(range(n_cuts), key=positions.__getitem__):
        stream.seek((positions[index] - 1) * record_size + _PREFIX.size)
        _read_exact(stream, block, cortes_path)
        sar = row[layout.sar]
        nonzero = np.flatnonzero(np.abs(sar) >= _NONZERO_TOLERANCE)
        if nonzero.size and (sar_offender is None or index < sar_offender[0]):
            slot = int(nonzero[0])
            sar_offender = (index, slot, float(sar[slot]))
        rhs[index] = row[0]
        pi_gnl[index] = row[1 : 1 + layout.gnl_width]
        pi_varm[index] = row[layout.varm]
        pi_qafl[index] = row[layout.qafl]
    if sar_offender is not None:
        _, slot, value = sar_offender
        raise ValueError(
            f"nonzero SAR coefficient pi_mx_sar_uhe{header.plant_codes[slot]} "
            f"= {value!r}; the importer never maps SAR"
        )

    ints = np.frombuffer(prefixes, dtype="<i4").reshape(n_cuts, _PREFIX.size // 4)
    return BoundaryCuts(
        header=header,
        boundary_stage=boundary_stage,
        cut_id=np.arange(n_cuts, 0, -1, dtype=np.int64),
        iteration=ints[:, 1].astype(np.int64),
        forward_pass_index=ints[:, 2].astype(np.int64),
        is_active=ints[:, 3] == 0,
        rhs=rhs,
        pi_varm=pi_varm,
        pi_qafl=pi_qafl,
        pi_gnl=pi_gnl,
    )


def read_cortes(
    cortes_path: Path,
    cortesh: Cortesh,
    *,
    boundary_stage: int | None = None,
) -> BoundaryCuts:
    """Read the boundary-stage cut records from ``cortes_path``.

    Takes the raw ``Cortesh`` (not :class:`CortesHeader`) so this can both
    build its own header (:func:`_build_header`, the same logic
    :func:`read_cortesh` uses) and resolve the consolidated archive's
    global chain-head index from ``cortesh.ultimo_registro_cortes_estagio``.
    The header is built from the *resolved* boundary stage below (derived
    from the partition dates or caller-supplied), which also drives
    :func:`_build_header`'s individualized-band gate and its fictitious-plant
    exclusion.

    A single-stage partition export (e.g. ``cortes-010.dat``) ends in a
    trailer carrying its dates (:func:`_partition_dates`); its chain starts at
    the last cut record before it. When ``boundary_stage`` is ``None`` it is
    derived, calendar-anchored, from those dates as
    ``(cut_stage_year - cortesh.ano_inicio_estudo) * 12 + cut_stage_month``.
    A file without a trailer is the consolidated archive (``cortes.dat``):
    ``boundary_stage`` is then *required* — the caller supplies the DECOMP
    coupling stage — and the chain starts at that stage's global chain head in
    ``cortesh.ultimo_registro_cortes_estagio``. Only the trailer, the chain's
    prefixes and the chain's own records are read; every cut of the chain is,
    however long it is.

    Raises ``FieldParseError`` naming the file if its size is not a whole
    number of the header's records, or a chain pointer leaves the file's cut
    records or cycles; ``UnsupportedSourceError`` for a PAR(p) order other
    than 12; ``ValueError`` if the resolved boundary stage falls outside the
    deck's individualized band, if a ``pi_mx_sar_uhe*`` coefficient is
    nonzero, or (for the consolidated archive) if ``boundary_stage`` is
    missing or has no unique ``estudo`` row in
    ``cortesh.ultimo_registro_cortes_estagio``.
    """
    record_size = int(cortesh.tamanho_registro_individualizado)
    file_size = cortes_path.stat().st_size
    if record_size <= 0 or file_size == 0 or file_size % record_size:
        raise FieldParseError(
            f"{cortes_path.name} is {file_size} bytes, not a whole number of the "
            f"{record_size}-byte cut records cortesh.dat declares.",
            path=str(cortes_path),
            field="tamanho_registro_individualizado",
        )
    n_positions = file_size // record_size

    with cortes_path.open("rb", buffering=0) as stream:
        partition_dates = _partition_dates(
            stream, cortes_path, n_positions, record_size
        )
        if boundary_stage is not None:
            resolved_boundary_stage = boundary_stage
        elif partition_dates is not None:
            _study_month, _study_year, cut_stage_month, cut_stage_year = partition_dates
            resolved_boundary_stage = (
                cut_stage_year - cortesh.ano_inicio_estudo
            ) * 12 + cut_stage_month
        else:
            raise ValueError(
                "boundary_stage is required for the consolidated archive "
                f"{cortes_path} (no partition dates in its final record); "
                "supply the DECOMP coupling stage"
            )
        header = _build_header(cortesh, boundary_stage=resolved_boundary_stage)
        layout = _record_layout(cortesh, header, record_size)

        if partition_dates is None:
            n_records = n_positions
            head = _resolve_global_chain_head(cortesh, resolved_boundary_stage)
        else:
            n_records = head = n_positions - 1
        positions, prefixes = _walk_chain(
            stream,
            cortes_path,
            head=head,
            n_records=n_records,
            record_size=record_size,
        )
        return _read_chain(
            stream,
            cortes_path,
            header=header,
            layout=layout,
            boundary_stage=resolved_boundary_stage,
            positions=positions,
            prefixes=prefixes,
            record_size=record_size,
        )
