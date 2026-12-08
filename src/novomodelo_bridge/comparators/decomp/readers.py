"""DECOMP output readers for results comparison.

Reads the ``dec_oper_*.csv`` operation tables, the ``relato``/``relato2``
general reports, ``decomp.tim`` and the FPHA reports from a DECOMP case
directory via ``idecomp``, returning Polars frames with the source's native
column names (1-based ``estagio``, node/scenario indices as written).
Alignment onto Novomodelo entity ids and stage indices happens in the
comparison layer, not here.

Reader-failure contract: every reader raises ``FileNotFoundError`` for an
absent file and ``ValueError`` for a file that parses empty -- never a silent
empty, since an empty frame from real-but-broken data fabricates a false
zero-vs-zero match, and silent-empty frames are idecomp's characteristic
failure mode on unexpected syntax (reads route through this layer per
``.claude/rules/bridge.md`` §5). The comparison turns either raise into a
report-file finding, most through :func:`read_or_note`, so a missing or
broken file costs the sections it feeds, never the comparison.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Protocol

import pandas as pd
import polars as pl
from idecomp.decomp import (
    AvlCortesFpha,
    DecDesvFpha,
    DecEstatFpha,
    Decomptim,
    DecOperEvap,
    DecOperGnl,
    DecOperInterc,
    DecOperRee,
    DecOperRheSoft,
    DecOperSist,
    DecOperUsih,
    DecOperUsit,
    EcoFpha,
    Relato,
    Relgnl,
)

from novomodelo_bridge.core.diagnostics import (
    emit,
    report_file_missing_diagnostic,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.core.errors import SourceRunIncompleteError
from novomodelo_bridge.core.paths import find_case_insensitive, find_matching

_LOG = logging.getLogger(__name__)

#: What the report leaves out without each operation table, completing
#: ``"<file> was not found, so ..."`` and ``"<file> could not be read, so
#: ..."``; every reader of one table shares its effect, so the note is one.
DEC_OPER_USIH_EFFECT = (
    "the report leaves out DECOMP's hydro plant operation and productivities, "
    "the production-function comparison and DECOMP's side of the generic "
    "constraints with hydro terms."
)
DEC_OPER_USIT_EFFECT = (
    "the report leaves out DECOMP's thermal generation and DECOMP's side of the "
    "generic constraints with thermal terms."
)
DEC_OPER_SIST_EFFECT = (
    "the report leaves out DECOMP's submarket results, its energy balance and "
    "the production-function comparison, and the cost breakdown leaves "
    "DECOMP's deficit cost in the unitemized constraint slack."
)


_OPERATION_TABLE = re.compile(r"^dec_oper_\w+\.csv$", re.IGNORECASE)
_RELATO_ERROR = re.compile(rb"\bERRO\b")


def _first_relato_error(path: Path) -> str | None:
    """The first ``ERRO`` line of a general report, whitespace collapsed."""
    try:
        with path.open("rb") as handle:
            for line in handle:
                if _RELATO_ERROR.search(line):
                    return " ".join(line.decode("latin-1").split())
    # The quote only explains the refusal, which stands without it.
    except OSError:
        pass
    return None


def require_run_results(case_dir: Path) -> None:
    """Refuse a deck directory that holds none of DECOMP's operation tables.

    DECOMP writes the ``dec_oper_*.csv`` tables once it finishes; without
    any, the comparison has nothing to compare, and would still parse every
    report a failed run leaves, which can hold millions of error lines.

    Raises:
        SourceRunIncompleteError: No ``dec_oper_*.csv`` in *case_dir*. The
            message quotes the first error the run's ``relato.rvN`` reports.
    """
    if find_matching(case_dir, _OPERATION_TABLE) is not None:
        return
    message = (
        "The DECOMP deck directory holds none of the operation tables "
        "(dec_oper_*.csv) DECOMP writes once it finishes, so there is nothing "
        "to compare."
    )
    relato = _resolve_relato(case_dir)
    error = None if relato is None else _first_relato_error(relato)
    if relato is not None and error is not None:
        message += f' The first error {relato.name} reports is "{error}".'
    raise SourceRunIncompleteError(message, path=str(case_dir))


def read_or_note(
    read: Callable[[Path], pl.DataFrame],
    file_name: str,
    case_dir: Path,
    effect: str,
    *,
    note_missing: bool = True,
) -> pl.DataFrame | None:
    """*read*'s table, or ``None`` after the finding for a missing or
    unreadable *file_name*.

    *effect* completes the finding's summary (see
    :func:`report_file_missing_diagnostic`). *note_missing* is ``False`` for a
    report the source model writes only for some decks: its absence is no
    finding.
    """
    try:
        return read(case_dir)
    except FileNotFoundError as exc:
        if note_missing:
            emit(
                report_file_missing_diagnostic(file_name, case_dir, effect),
                logger=_LOG,
            )
        else:
            _LOG.info("No %s: %s", file_name, exc)
    except ValueError as exc:
        emit(
            report_file_unreadable_diagnostic(file_name, case_dir, effect, exc),
            logger=_LOG,
        )
    return None


class _TableFile(Protocol):
    """The idecomp reader surface the operation readers rely on."""

    @property
    def tabela(self) -> pd.DataFrame | None: ...


class _TableReader(Hashable, Protocol):
    def read(self, path: str, /, version: str | None = None) -> _TableFile: ...


#: The source-model release stamped in a result file's banner, e.g.
#: ``Versao 32.15.1_coin``; the files are ISO-8859-1, so it is matched on bytes.
_SOURCE_MODEL_VERSION = re.compile(rb"Versao\s+(\d+(?:\.\d+)*)")
_BANNER_BYTES = 4096


def _numeric_version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _source_model_version(path: Path) -> str | None:
    """The source-model release in *path*'s banner, or ``None`` without one."""
    with path.open("rb") as handle:
        match = _SOURCE_MODEL_VERSION.search(handle.read(_BANNER_BYTES))
    return match.group(1).decode("ascii") if match else None


def _table_format_key(path: Path, reader_cls: _TableReader) -> str | None:
    """The ``reader_cls.VERSIONS`` key of the layout *path* was written in.

    Picks the newest key no newer than the banner's release, compared as
    numbers: idecomp's own ``read(version=...)`` compares them as strings, so
    handing it the raw release (``32.15.1``) resolves to an older layout than
    ``32.9`` and reads the columns shifted. A file without a banner, or a
    reader without registered layouts, is read in the reader's default layout.

    Raises:
        ValueError: The banner names a release older than every registered
            layout.
    """
    versions: Mapping[str, object] | None = getattr(reader_cls, "VERSIONS", None)
    if not versions:
        return None
    release = _source_model_version(path)
    if release is None:
        _LOG.debug("%s has no source-model version banner", path.name)
        return None
    target = _numeric_version(release)
    eligible = [key for key in versions if _numeric_version(key) <= target]
    if not eligible:
        raise ValueError(
            f"{path.name} was written by DECOMP {release}, older than every "
            f"layout this reader knows ({', '.join(sorted(versions))})"
        )
    key = max(eligible, key=_numeric_version)
    _LOG.debug("Reading %s (DECOMP %s) in the %s layout", path.name, release, key)
    return key


def _resolve_result_file(case_dir: Path, filename: str) -> Path | None:
    """Resolve *filename* case-insensitively in *case_dir* (the deck root).

    Every DECOMP result file is read from the case root; a missing
    *case_dir*, or *filename* absent from it, is a silent miss, not an
    error -- callers translate a `None` return into `FileNotFoundError`
    themselves.
    """
    return find_case_insensitive(case_dir, filename)


def _finalize_table(path: Path, table: pd.DataFrame | None) -> pl.DataFrame:
    """Reject an empty/None parse (see the module docstring), debug-log the
    row count, and convert to Polars."""
    if table is None or table.empty:
        raise ValueError(
            f"{path} parsed empty; the run's outputs look incomplete or the "
            "file syntax is unsupported"
        )
    _LOG.debug("Read %s: %d rows", path.name, len(table))
    return pl.from_pandas(table)


def _read_dec_oper(
    case_dir: Path,
    filename: str,
    reader_cls: _TableReader,
) -> pl.DataFrame:
    """Read one ``dec_oper_*`` table, rejecting missing or empty parses."""
    path = _resolve_result_file(case_dir, filename)
    if path is None:
        raise FileNotFoundError(f"{filename} not found in {case_dir}")
    stat = path.stat()
    return _parse_dec_oper((path, stat.st_mtime_ns, stat.st_size), reader_cls)


@functools.lru_cache(maxsize=16)
def _parse_dec_oper(
    version: tuple[Path, int, int], reader_cls: _TableReader
) -> pl.DataFrame:
    """Parse a table once per file *version* (path, mtime, size): one
    comparison reads the larger tables several times."""
    path = version[0]
    layout = _table_format_key(path, reader_cls)
    return _finalize_table(path, reader_cls.read(str(path), version=layout).tabela)


def read_dec_oper_sist(case_dir: Path) -> pl.DataFrame:
    """Per-(stage, node, scenario, block, submarket) system operation.

    Includes demand, generation by family (hydro/thermal/anticipated/wind/
    small plants), exchanges, the Itaipu 50/60 Hz split, deficit, stored
    energy, and the marginal cost (``cmo``).
    """
    return _read_dec_oper(case_dir, "dec_oper_sist.csv", DecOperSist)


def read_dec_oper_usih(case_dir: Path) -> pl.DataFrame:
    """Per-hydro operation: storage, flows (natural/incremental/turbined/
    spilled/withdrawn/evaporated), generation, and available capacity
    (``potencia_disponivel_MW`` — the availability-rule oracle)."""
    return _read_dec_oper(case_dir, "dec_oper_usih.csv", DecOperUsih)


def read_dec_oper_usit(case_dir: Path) -> pl.DataFrame:
    """Per-thermal operation: generation with its effective min/max bounds
    and incremental cost."""
    return _read_dec_oper(case_dir, "dec_oper_usit.csv", DecOperUsit)


def read_dec_oper_interc(case_dir: Path) -> pl.DataFrame:
    """Per-exchange operation: origin/destination flows, losses, and the
    effective capacity."""
    return _read_dec_oper(case_dir, "dec_oper_interc.csv", DecOperInterc)


def read_dec_oper_rhesoft(case_dir: Path) -> pl.DataFrame:
    """Per-RHE-soft-constraint operation: achieved stored energy against its
    limit, and the violation the soft treatment absorbed.

    Native columns: ``estagio``, ``no``, ``cenario``, ``codigo_restricao``,
    ``limite_MW``, ``valor_MW``, ``violacao_absoluta_MW``,
    ``violacao_percentual``. ``codigo_restricao`` is the same ``HE``/``CM``
    register id (``constraint_registers.ConstraintRecord.constraint_id``)
    the conversion-time RHE emitter (``decomp.converters.constraints.
    emit_rhe_generics``) names its novomodelo constraint after (``"RHE_<id>"``).

    This is the RHE (soft minimum-stored-energy) constraints'
    own achieved LHS, straight from the source model -- the Constraints tab's
    DECOMP-side LHS derivation (`results._rhe_lhs_lookup`) reads
    ``valor_MW``/``violacao_absoluta_MW`` from here rather than re-deriving
    the register's ρ_acum-weighted cascade sum a second time."""
    return _read_dec_oper(case_dir, "dec_oper_rhesoft.csv", DecOperRheSoft)


def read_dec_oper_gnl(case_dir: Path) -> pl.DataFrame:
    """Per-anticipated-thermal (GNL) operation: dispatch bounds, incremental
    cost, and the fuel cost (``custo_geracao``, native k$). Resolved via the
    same root-only lookup shared with every other ``dec_oper_*`` table."""
    return _read_dec_oper(case_dir, "dec_oper_gnl.csv", DecOperGnl)


def read_dec_oper_evap(case_dir: Path) -> pl.DataFrame:
    """Per-hydro/stage/node/scenario reservoir evaporation.

    Verified (idecomp 1.14.2, ``DecOperEvap.tabela``) native columns:
    ``estagio``, ``no``, ``cenario``, ``codigo_usina``, ``nome_usina``,
    ``codigo_submercado``, ``codigo_ree``, ``volume_util_inicial_hm3``,
    ``volume_util_inicial_percentual``, ``volume_util_final_hm3``,
    ``volume_util_final_percentual``, ``evaporacao_modelo_hm3`` (the fitted
    monthly-coefficient estimate), ``evaporacao_calculada_hm3`` (the volume
    the run's own water balance actually applied over the stage -- hm³, a
    volume, not a flow), ``desvio_absoluto_hm3``, ``desvio_percentual``.
    Unlike `read_dec_oper_usih`/`read_dec_oper_ree`, this table carries no
    ``patamar`` column -- it is already one row per (stage, node, scenario,
    plant), with no sub-stage block breakdown to fold. The
    source for the evaporation comparison (`results.
    _evaporation_result_comparisons`), which reconciles
    ``evaporacao_calculada_hm3`` (hm³) against Novomodelo's ``evaporation_m3s``
    (m³/s) via the stage's own hours."""
    return _read_dec_oper(case_dir, "dec_oper_evap.csv", DecOperEvap)


def read_dec_oper_ree(case_dir: Path) -> pl.DataFrame:
    """Per-REE (reservoir-equivalent-energy) operation: natural inflow energy
    (``ena_MWmes``) and stored energy (``earm_inicial``/``earm_final``, both
    absolute ``_MWmes`` and ``_percentual``, plus ``earm_maximo_MWmes``), one
    row per (stage, node, scenario, REE). The DECOMP-side source
    for the REE energy rollup -- Novomodelo has no REE entity, so its counterpart
    values Novomodelo's plant storage and inflow with DECOMP's own definition
    (see `ree_energy`)."""
    return _read_dec_oper(case_dir, "dec_oper_ree.csv", DecOperRee)


def _resolve_revisioned_file(case_dir: Path, stem: str) -> Path | None:
    """Locate a revision-suffixed result file (``<stem>.rvN``) in *case_dir*
    (the deck root).

    Shared by every reader whose filename carries the deck's own revision
    number as a suffix instead of a fixed extension -- the general report
    (``relato.rvN``) and the FPHA files (``avl_cortesfpha_dec.rvN``,
    ``dec_estatfpha.rvN``, ``dec_desvfpha.rvN``, ``eco_fpha_.rvN``), unlike
    the fixed-name ``dec_oper_*.csv``/``decomp.tim`` tables
    `_resolve_result_file` resolves.
    """
    return find_matching(
        case_dir, re.compile(rf"^{re.escape(stem)}\.rv\d+$", re.IGNORECASE)
    )


def _resolve_relato(case_dir: Path) -> Path | None:
    """Locate the revision-suffixed general report (``relato.rvN``) in
    *case_dir* (the deck root)."""
    return _resolve_revisioned_file(case_dir, "relato")


def _resolve_relato2(case_dir: Path) -> Path | None:
    """Locate the revision-suffixed second report (``relato2.rvN``) in
    *case_dir* (the deck root).

    ``relato2`` holds the per-realization operation report for the
    scenario-fan stage(s) the aggregate ``relato`` omits; it is optional -- a
    deck without a fan stage has none. The ``^relato\\.rv\\d+$`` pattern
    `_resolve_relato` uses does not match ``relato2.rvN`` (the char after
    ``relato`` is a digit, not ``.``), so the two never collide.
    """
    return _resolve_revisioned_file(case_dir, "relato2")


def _read_relato(path: Path) -> Relato:
    stat = path.stat()
    return _parse_relato((path, stat.st_mtime_ns, stat.st_size))


@functools.lru_cache(maxsize=2)
def _parse_relato(version: tuple[Path, int, int]) -> Relato:
    """Parse a general report once per file *version* (path, mtime, size):
    one comparison reads several of its tables."""
    return Relato.read(str(version[0]))


def _read_relato_table(case_dir: Path, attr: str) -> pl.DataFrame:
    """Read one named pandas table off the general report (``relato.rvN``).

    Resolves the relato file via `_resolve_relato` (root-only), reads it
    via ``Relato.read``, and pulls the table at ``getattr(relato, attr)``.
    Shared by every ``relato``-backed reader (convergence, energy balance,
    and later costs and membership).
    """
    path = _resolve_relato(case_dir)
    if path is None:
        raise FileNotFoundError(f"no relato.rvN found in {case_dir}")
    table = getattr(_read_relato(path), attr)
    if table is None or table.empty:
        raise ValueError(f"{path} has no {attr} table")
    return pl.from_pandas(table)


def read_relato_convergence(case_dir: Path) -> pl.DataFrame:
    """Read the convergence table (``iteracao``, ``zinf``, ``zsup``,
    ``gap_percentual``, …) from the general report."""
    return _read_relato_table(case_dir, "convergencia")


def read_decomp_tim(case_dir: Path) -> pl.DataFrame:
    """Read the wall-clock timing table (``Etapa``, ``Tempo``) from
    ``decomp.tim``.

    ``Etapa`` names the phase (e.g. ``Leitura de Dados``, ``Convergencia``,
    ``Impressao``, ``Tempo Total``); columns are returned unrenamed, with no
    phase-name mapping — that belongs to the caller.
    """
    path = _resolve_result_file(case_dir, "decomp.tim")
    if path is None:
        raise FileNotFoundError(f"decomp.tim not found in {case_dir}")
    return _finalize_table(path, Decomptim.read(str(path)).tempos_etapas)


def read_relato_costs(case_dir: Path) -> pl.DataFrame:
    """Read the per-(stage, scenario) operating cost table (present/future
    cost, thermal generation, deviation/spillage/turbining penalties, and
    the per-submarket marginal cost) from the general report.

    Costs are **native k$**, unconverted -- converted once in the analysis
    layer, see `results.reconcile_kdollars_to_reais`.
    """
    return _read_relato_table(case_dir, "relatorio_operacao_custos")


def read_relato2_costs(case_dir: Path) -> pl.DataFrame:
    """Read the fan-stage per-(stage, scenario) operating cost table from the
    second report (``relato2.rvN``).

    ``relato2`` carries the detailed per-realization operation report for the
    scenario-fan (e.g. monthly) stage(s) that ``relato``'s aggregate
    ``relatorio_operacao_custos`` omits -- the *same* cost columns
    (``custo_presente``/``custo_futuro``/``geracao_termica``/penalties) with
    one row per (``estagio``, ``cenario``) and the real tree ``probabilidade``
    per row. Parsed with idecomp's ``Relato`` reader, which reads ``relato2``
    with the same block format as ``relato``.

    A deck with no scenario fan has no second report, so the comparison
    reports this one missing or without its cost table only when DECOMP's
    operation has a fan stage.

    Costs are **native k$**, unconverted -- converted once in the analysis
    layer, see `results.reconcile_kdollars_to_reais`.
    """
    path = _resolve_relato2(case_dir)
    if path is None:
        raise FileNotFoundError(f"no relato2.rvN found in {case_dir}")
    table = _read_relato(path).relatorio_operacao_custos
    if table is None or table.empty:
        raise ValueError(f"{path} has no relatorio_operacao_custos table")
    return pl.from_pandas(table)


def read_relgnl_operation(case_dir: Path) -> pl.DataFrame:
    """Read the per-(stage, scenario) GNL operation table of the GNL report
    (``relgnl.rvN``).

    One row per GNL plant and delivery period it signals: ``semana`` names the
    week or month, with a trailing ``*`` on a period committed before the
    study and ``MENSAL`` on the monthly summary line, and ``custo`` is the
    cost of the generation signalled for it.

    Costs are **native k$**, unconverted -- converted once in the analysis
    layer, see `results.reconcile_kdollars_to_reais`.
    """
    path = _resolve_revisioned_file(case_dir, "relgnl")
    if path is None:
        raise FileNotFoundError(f"no relgnl.rvN found in {case_dir}")
    table = Relgnl.read(str(path)).relatorio_operacao_termica
    if table is None or table.empty:
        raise ValueError(f"{path} has no relatorio_operacao_termica table")
    return pl.from_pandas(table)


def read_relato_membership(case_dir: Path) -> pl.DataFrame:
    """Read the hydro-plant -> REE -> submarket membership table
    (``codigo_usina``, ``nome_usina``, ``codigo_ree``, ``nome_ree``,
    ``codigo_submercado``, ``nome_submercado``, ``nome_submercado_newave``)
    from the general report.

    The sole source that attributes a hydro plant to its REE --
    neither `DecompIdMap` nor any ``dec_oper_*`` table carries that
    membership, so `results._ree_result_comparisons` places Novomodelo's
    plants in their REE and subsystem through this table instead.
    """
    return _read_relato_table(case_dir, "uhes_rees_submercados")


# --- FPHA (fitted production function) readers ---
#
# All resolved via `_resolve_revisioned_file` (root-only, `<stem>.rvN`):
# `avl_cortesfpha_dec` (the fitted planes), `dec_desvfpha` (per-hydro/stage/
# scenario/block deviation between the "true" nonlinear generation and the
# piecewise-linear fit the LP actually consumed), `eco_fpha_` (per-hydro/stage
# fitting-grid bounds and node counts), and `dec_estatfpha` (a single deck-wide
# deviation summary, no per-hydro/stage key).


def _read_revisioned_table(
    case_dir: Path,
    stem: str,
    reader_cls: _TableReader,
) -> pl.DataFrame:
    """Read one revision-suffixed (``<stem>.rvN``) ``.tabela``-shaped table,
    rejecting missing or empty parses.

    Mirrors :func:`_read_dec_oper`'s shape exactly, but resolves via
    `_resolve_revisioned_file` instead of an exact filename -- shared by the
    FPHA readers whose filenames carry the deck's own revision suffix the
    way ``dec_oper_*.csv`` does not.
    """
    path = _resolve_revisioned_file(case_dir, stem)
    if path is None:
        raise FileNotFoundError(f"{stem}.rvN not found in {case_dir}")
    return _finalize_table(path, reader_cls.read(str(path)).tabela)


def read_dec_desvfpha(case_dir: Path) -> pl.DataFrame:
    """Read the per-hydro FPHA deviation table (``dec_desvfpha.rvN``).

    One row per (hydro, stage, node, block): the realized ``(volume_total_hm3,
    vazao_turbinada_m3s, vazao_vertida_m3s)`` operating point, the "true"
    nonlinear generation (``geracao_hidraulica_fph``), the piecewise-linear
    fit the LP actually consumed at that point (``geracao_hidraulica_fpha``),
    and their signed deviation (``desvio_absoluto_MW``/``desvio_percentual``
    -- "absoluto" means "in MW", not ``abs()``-ed; ``fpha - fph``).
    """
    return _read_revisioned_table(case_dir, "dec_desvfpha", DecDesvFpha)


def read_eco_fpha(case_dir: Path) -> pl.DataFrame:
    """Read the per-hydro/stage FPHA fitting-grid echo (``eco_fpha_.rvN``).

    One row per (hydro, stage): the volume/turbined-flow fitting-grid bounds
    and node counts (``numero_pontos_volume_armazenado``/
    ``numero_pontos_vazao_turbinada``, ``volume_armazenado_minimo/maximo``,
    ``vazao_turbinada_minima/maxima``) and the plant's generation bounds --
    the grid the source model's own fit was built on, not the fitted
    coefficients themselves. ``eco_fpha.rvN`` is also accepted. The table's
    closing separator line parses as an all-null row and is dropped.
    """
    path = _resolve_revisioned_file(case_dir, "eco_fpha_") or (
        _resolve_revisioned_file(case_dir, "eco_fpha")
    )
    if path is None:
        raise FileNotFoundError(f"eco_fpha_.rvN not found in {case_dir}")
    table = _finalize_table(path, EcoFpha.read(str(path)).tabela)
    return table.filter(pl.col("codigo_usina").is_not_null()).with_columns(
        pl.col("codigo_usina", "estagio").cast(pl.Int64)
    )


def read_avl_cortesfpha(case_dir: Path) -> pl.DataFrame:
    """Read the fitted FPHA planes (``avl_cortesfpha_dec.rvN``).

    One row per (hydro, stage, plane): ``GH <= fator_correcao · (rhs +
    coeficiente_volume_util · V_u + coeficiente_vazao_turbinada · Q +
    coeficiente_vazao_vertida · S + coeficiente_vazao_lateral · Q_lat)``, with
    ``V_u`` the volume above the plant's ``hidr.dat`` minimum and ``Q_lat`` the
    lateral flow its ``VU`` registers route into the tailrace.
    """
    return _read_revisioned_table(case_dir, "avl_cortesfpha_dec", AvlCortesFpha)


def read_dec_estatfpha(case_dir: Path) -> pl.DataFrame:
    """Read the deck-wide FPHA deviation summary (``dec_estatfpha.rvN``).

    A ``variavel``/``valor`` key-value table (e.g. mean deviation in MW, %
    of total generation, split reservoir vs. run-of-river) -- unlike every
    other reader in this module, it carries no per-hydro or per-stage key,
    so it cannot join into a per-(hydro, stage) frame; it is surfaced as
    deck-wide context only (see `results._log_decomp_fpha_deck_summary`).
    """
    path = _resolve_revisioned_file(case_dir, "dec_estatfpha")
    if path is None:
        raise FileNotFoundError(f"dec_estatfpha.rvN not found in {case_dir}")
    return _finalize_table(path, DecEstatFpha.read(str(path)).estatisticas_desvios)
