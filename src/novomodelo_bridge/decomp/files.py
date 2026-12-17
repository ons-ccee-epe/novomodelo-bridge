"""Deck file discovery via caso.dat -> the revision index file.

LIBS files come only from the LIBS index that ``dadger``'s ``FA`` register
names (:mod:`novomodelo_bridge.core.libs_index`); a deck without ``FA`` has none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity
from novomodelo_bridge.core.errors import SourceFileError
from novomodelo_bridge.core.libs_index import (
    HIDRELETRICA_CURVAJUSANTE,
    INDEX_FILENAME,
    PARQUE_EOLICO_EQUIVALENTE_PREFIX,
    RESTRICAO_ELETRICA_ESPECIAL,
    ConventionalFile,
    ignored_files,
    read_libs_index,
    unindexed_files_diagnostic,
)
from novomodelo_bridge.core.paths import find_case_insensitive

#: Opens a comment line in the deck's register and index files.
REGISTER_COMMENT_PREFIX = "&"


@dataclass(frozen=True)
class DecompFiles:
    """Resolved input files of one deck revision."""

    revision: str
    dadger: Path
    vazoes: Path
    hidr: Path
    dadgnl: Path | None
    renovaveis: Path | None
    polinjus: Path | None
    #: The deck's LIBs-era electrical-constraint file, from the LIBS index;
    #: ``None`` when the index lists none.
    libs_restricao_eletrica: Path | None = None
    #: The deck's boundary-FCF header file (``cortesh.dat``), the one the
    #: deck's ``FC NEWV21`` record names or, failing that, the ``cortesh*``
    #: glob idiom; ``None`` when neither finds one.
    cortesh: Path | None = None
    #: The deck's boundary-FCF cut-record file: a single-stage partition
    #: export (``cortes-<estagio>.dat``, preferred) or the consolidated
    #: archive (``cortes.dat``), the one the deck's ``FC NEWCUT`` record
    #: names or the glob idiom; ``None`` when absent.
    cortes: Path | None = None
    #: The LIBS index file ``FA`` names; ``None`` when ``dadger`` has no ``FA``.
    libs_index: Path | None = None
    #: The per-posto monthly long-term mean inflows (``mlt.dat``).
    mlt: Path | None = None

    @property
    def fixed_column_files(self) -> list[Path]:
        """The resolved inputs whose reader slices fixed columns."""
        return [path for path in (self.dadger, self.dadgnl) if path is not None]

    def boundary_cut_files(self) -> tuple[Path, Path] | None:
        """The boundary FCF's ``(cortesh, cortes)`` files, ``None`` unless the
        deck has both."""
        if self.cortesh is None or self.cortes is None:
            return None
        return self.cortesh, self.cortes


#: ``FC`` register mnemonics (``idecomp.decomp.Dadger.fc()``) naming the
#: boundary-FCF header and cut-record files respectively.
_FC_TIPO_CORTESH = "NEWV21"
_FC_TIPO_CORTES = "NEWCUT"

#: ``FA``/``FJ``/``FC`` registers (``idecomp.decomp.modelos.dadger``):
#: identifier at columns 0:4, file name at columns 4:54, 4:16 and 14:214; the
#: ``FC`` mnemonic at columns 4:10.
_FA_IDENTIFIER, _FA_NAME = "FA  ", slice(4, 54)
_FJ_IDENTIFIER, _FJ_NAME = "FJ  ", slice(4, 16)
_FC_IDENTIFIER, _FC_MNEMONIC, _FC_NAME = "FC  ", slice(4, 10), slice(14, 214)


@dataclass(frozen=True)
class _FcRecord:
    """A boundary-FCF file the deck's ``FC`` register names."""

    mnemonic: str
    #: As the record writes it: relative to the deck folder, possibly outside it.
    name: str


@dataclass(frozen=True)
class _FileRegisters:
    """The file names a dadger's ``FA``, ``FJ`` and ``FC`` lines give, in deck order."""

    fa: tuple[str, ...]
    fj: tuple[str, ...]
    fc: tuple[_FcRecord, ...]


def _file_registers(dadger: Path) -> _FileRegisters:
    """Scan *dadger*'s file registers as fixed-width text.

    A text scan, not a :class:`idecomp.decomp.Dadger` parse: the full parse
    right after discovery reports a malformed deck, including an unreadable
    *dadger*, for which this returns no names.
    """
    try:
        text = dadger.read_text(encoding="latin-1")
    except OSError:
        return _FileRegisters(fa=(), fj=(), fc=())
    fa: list[str] = []
    fj: list[str] = []
    fc: list[_FcRecord] = []
    for line in text.splitlines():
        identifier = line[:4]
        if identifier == _FA_IDENTIFIER and (name := line[_FA_NAME].strip()):
            fa.append(name)
        elif identifier == _FJ_IDENTIFIER and (name := line[_FJ_NAME].strip()):
            fj.append(name)
        elif identifier == _FC_IDENTIFIER and (name := line[_FC_NAME].strip()):
            fc.append(_FcRecord(line[_FC_MNEMONIC].strip().upper(), name))
    return _FileRegisters(fa=tuple(fa), fj=tuple(fj), fc=tuple(fc))


def _fc_record_path(
    records: Sequence[_FcRecord], mnemonic: str, deck_dir: Path
) -> Path | None:
    """The first existing file a *mnemonic* record names, or ``None``."""
    for record in records:
        if record.mnemonic != mnemonic:
            continue
        # `.resolve()` collapses a `..` in the name (`../../cortesh.dat`).
        candidate = (deck_dir / record.name).resolve()
        if candidate.is_file():
            return candidate
    return None


def _register_file(names: Sequence[str], register: str, src: Path) -> Path | None:
    """The deck file *register* names, or ``None`` when *dadger* has none.

    Raises:
        SourceFileError: the register names two different files, or a file not
            in the deck folder.
    """
    distinct = sorted({name.lower() for name in names})
    if not distinct:
        return None
    if len(distinct) > 1:
        raise SourceFileError(
            f"dadger has {register} registers naming different files: "
            f"{', '.join(distinct)}",
            path=str(src),
            field=register,
        )
    path = find_case_insensitive(src, names[0])
    if path is None:
        raise SourceFileError(
            f"dadger's {register} register names {names[0]}, which is not in {src}",
            path=str(src / names[0]),
            field=register,
        )
    return path


def _polinjus(fj: Path | None, indexed: Path | None) -> Path | None:
    """The polinjus file ``FJ`` and the LIBS index declare.

    Raises:
        SourceFileError: they name different files.
    """
    if fj is not None and indexed is not None and fj != indexed:
        raise SourceFileError(
            f"dadger's FJ register names {fj.name}, but the LIBS index lists "
            f"{HIDRELETRICA_CURVAJUSANTE} in {indexed.name}",
            path=str(fj),
            field="FJ",
        )
    return fj if fj is not None else indexed


def discover_decomp_files(src: Path) -> DecompFiles:
    """Resolve the deck files via ``caso.dat`` → the revision index file."""
    from idecomp.libs import Indices

    caso = src / "caso.dat"
    if not caso.is_file():
        raise SourceFileError(
            f"{caso} not found; not a deck directory",
            path=str(src),
            field="caso.dat",
        )
    revision = caso.read_text(encoding="latin-1").split()[0]

    names: list[str] = []
    index = src / revision
    if index.is_file():
        names = [
            stripped
            for line in index.read_text(encoding="latin-1").splitlines()
            if (stripped := line.strip())
            and not stripped.startswith(REGISTER_COMMENT_PREFIX)
        ]

    def find(prefix: str, required: bool, *, exclude: str | None = None) -> Path | None:
        def is_candidate(name: str) -> bool:
            lname = name.lower()
            return lname.startswith(prefix) and (
                exclude is None or not lname.startswith(exclude)
            )

        for name in names:
            if is_candidate(name):
                path = src / name
                if path.is_file():
                    return path
        matches = sorted(p for p in src.glob(f"{prefix}*") if is_candidate(p.name))
        if matches:
            return matches[0]
        if required:
            raise SourceFileError(
                f"no {prefix}* file found in {src}",
                path=str(src),
                field=prefix,
            )
        return None

    dadger = find("dadger", required=True)
    vazoes = find("vazoes", required=True)
    hidr = find("hidr", required=True)
    dadgnl = find("dadgnl", required=False)
    mlt = find("mlt", required=False)
    assert dadger is not None and vazoes is not None and hidr is not None
    registers = _file_registers(dadger)
    libs_index = _register_file(registers.fa, "FA", src)
    libs = read_libs_index(src, libs_index, Indices.read)
    # Prefer the deck's own FC record over the glob: its name may point
    # outside `src`, which the glob can never find.
    # The `cortes-` prefix is tried before the broader `cortes` so a
    # single-stage partition export wins over the consolidated `cortes.dat`
    # archive when both are present (matching `fcf/cortes.py`'s trailer-based
    # shape detection); `exclude="cortesh"` keeps the `cortes` glob from
    # mistaking the header file for the record file.
    cortesh = _fc_record_path(registers.fc, _FC_TIPO_CORTESH, src) or find(
        "cortesh", required=False
    )
    cortes = (
        _fc_record_path(registers.fc, _FC_TIPO_CORTES, src)
        or find("cortes-", required=False)
        or find("cortes", required=False, exclude="cortesh")
    )
    return DecompFiles(
        revision=revision,
        dadger=dadger,
        vazoes=vazoes,
        hidr=hidr,
        dadgnl=dadgnl,
        renovaveis=libs.path_for_family(PARQUE_EOLICO_EQUIVALENTE_PREFIX),
        polinjus=_polinjus(
            _register_file(registers.fj, "FJ", src),
            libs.path(HIDRELETRICA_CURVAJUSANTE),
        ),
        libs_restricao_eletrica=libs.path(RESTRICAO_ELETRICA_ESPECIAL),
        cortesh=cortesh,
        cortes=cortes,
        libs_index=libs_index,
        mlt=mlt,
    )


def unindexed_libs_diagnostic(files: DecompFiles) -> Diagnostic | None:
    """INFO naming the deck files that look like LIBS inputs but that the
    deck does not declare, or ``None`` when there are none."""
    conventional = [
        ConventionalFile("polinjus*", HIDRELETRICA_CURVAJUSANTE, files.polinjus),
        ConventionalFile(
            "renovaveis*", f"{PARQUE_EOLICO_EQUIVALENTE_PREFIX}*", files.renovaveis
        ),
        ConventionalFile(
            "lib_restricao-eletrica-especial*.csv",
            RESTRICAO_ELETRICA_ESPECIAL,
            files.libs_restricao_eletrica,
        ),
        ConventionalFile(INDEX_FILENAME, "FA register (dadger)", files.libs_index),
    ]
    return unindexed_files_diagnostic(
        ignored_files(files.dadger.parent, conventional),
        remediation=(
            "To have a file read, list its record in the LIBS index, and name the "
            "index itself in a dadger FA register; otherwise this is informational."
        ),
    )


def missing_cut_files_diagnostic(files: DecompFiles) -> Diagnostic | None:
    """WARNING naming the cut files the ``FC`` records of *files*' ``dadger``
    declare but discovery did not find, or ``None`` when both files were
    found or ``dadger`` has no ``FC`` record."""
    if files.boundary_cut_files() is not None:
        return None
    records = _file_registers(files.dadger).fc
    if not records:
        return None
    rows: list[list[str]] = []
    for mnemonic, found in (
        (_FC_TIPO_CORTESH, files.cortesh),
        (_FC_TIPO_CORTES, files.cortes),
    ):
        if found is not None:
            continue
        names = [r.name for r in records if r.mnemonic == mnemonic]
        rows.extend([f"FC {mnemonic}", name] for name in names or ["not declared"])
    return Diagnostic(
        code="boundary-fcf-cut-files-missing",
        severity=Severity.WARNING,
        category="Boundary FCF",
        title=f"Boundary cost-to-go not imported: cut files not found ({len(rows)})",
        summary=(
            "The FC records of dadger.rvN couple the study to a NEWAVE cost-to-go "
            "function, but the listed cut files are not in place, so the case is "
            "converted without a boundary cost-to-go: the run gives no value to "
            "the water stored at the end of the study, where DECOMP prices it "
            "with these cuts."
        ),
        table=DiagnosticTable(columns=["Record", "File"], rows=rows),
        remediation=(
            "Give dadger.rvN an FC NEWV21 and an FC NEWCUT record and put the files "
            "they name where they point, relative to the deck folder, or convert "
            "with --no-fcf to leave the boundary cost-to-go out."
        ),
    )


def boundary_not_imported_diagnostic(files: DecompFiles) -> Diagnostic:
    """The finding for a deck without both cut files: the WARNING when its
    ``FC`` records name files not found, else the note that it declares none."""
    return missing_cut_files_diagnostic(files) or Diagnostic(
        code="boundary-fcf-cut-files-absent",
        severity=Severity.INFO,
        category="Boundary FCF",
        title="Boundary cost-to-go not imported: the deck has no cut files",
        summary=(
            "The deck declares no cortes or cortesh file, so the case is "
            "converted without a boundary cost-to-go."
        ),
    )
