"""The ``dger.dat`` switches that gate optional inputs the converter reads.

NEWAVE consults a switch line before it reads several optional inputs, so a
file that is present but switched off plays no part in its run. The converter
mirrors that, so the converted case models what NEWAVE actually ran, and
reports every input it leaves out for that reason. A switch line absent from
``dger.dat`` counts as on, except REST. DEFL. MAXIMA and REST.HID. VAZAO(RHQ):
their legend is ``=0 NAO CONSIDERA, =1 CONSIDERA`` and NEWAVE reads a missing
value as 0, so the line counts as off.

The ``sazonaliza_*`` post-study flags, SAZ. GTMIN E GTMAX among them, gate no
input and are read through ``PostStudyFlags``: 1 repeats the last study year's
months in the post-study, any other value holds one stage, and an absent line
counts as off because NEWAVE reads a missing value as 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from inewave.newave import Dger

    from novomodelo_bridge.newave.files import NewaveFiles

SWITCH_OFF_CODE = "dger-switch-off"
_CATEGORY = "Input switches"


@dataclass(frozen=True)
class Switch:
    """One ``dger.dat`` switch and the input it gates.

    ``label`` is the line label as NEWAVE prints it, ``value`` the raw integer
    (``None`` when the line is absent), ``on`` whether ``ignored`` is
    considered, and ``ignored`` names the input in user-facing text.
    """

    label: str
    value: int | None
    on: bool
    ignored: str


def _read_line(dger: Dger, field: str) -> int | None:
    value = getattr(dger, field, None)
    # An absent line reads as None, and so does anything that is not
    # a number (a blank field, a test double): the input is considered,
    # except REST. DEFL. MAXIMA, which reads None as 0.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value)


@dataclass(frozen=True)
class DgerSwitches:
    agrint: Switch
    bombeamento: Switch
    c_adic: Switch
    canal_desvio: Switch
    ghmin: Switch
    re_dat: Switch
    restricao_eletrica: Switch
    restricao_vazao: Switch
    max_outflow: Switch
    min_outflow: Switch
    turbined_max: Switch
    turbined_min: Switch

    @classmethod
    def from_dger(cls, dger: Dger) -> DgerSwitches:
        def plain(field: str, label: str, ignored: str) -> Switch:
            value = _read_line(dger, field)
            return Switch(label, value, value is None or value != 0, ignored)

        turbining = _read_line(dger, "restricao_turbinamento")
        drop_min_outflow = _read_line(dger, "desconsidera_vazao_minima")
        max_outflow = _read_line(dger, "restricao_defluencia") or 0
        restricao_vazao = _read_line(dger, "restricoes_rhq") or 0
        return cls(
            agrint=plain("agrupamento_livre", "AGRUPAMENTO LIVRE", "agrint.dat"),
            bombeamento=plain(
                "estacoes_bombeamento", "ESTACOES BOMBEAMENTO", "pumping stations"
            ),
            c_adic=plain(
                "considera_carga_adicional", "CONS. CARGA ADICIONAL", "c_adic.dat"
            ),
            canal_desvio=plain(
                "canal_desvio", "CANAL DE DESVIO", "CDESVIO records of modif.dat"
            ),
            ghmin=plain("considera_ghmin", "CONSIDERA GHMIN", "ghmin.dat"),
            re_dat=plain("restricoes_eletricas", "RESTRICOES ELETRICAS", "re.dat"),
            restricao_eletrica=plain(
                "restricoes_eletricas_especiais",
                "RESTRICOES ELETRICAS ESPECIAIS",
                "restricao-eletrica.csv",
            ),
            restricao_vazao=Switch(
                "REST.HID. VAZAO(RHQ)",
                restricao_vazao,
                restricao_vazao != 0,
                "restricao-vazao.csv",
            ),
            max_outflow=Switch(
                "REST. DEFL. MAXIMA",
                max_outflow,
                max_outflow != 0,
                "VAZMAXT records of modif.dat",
            ),
            # Inverted: 1 tells NEWAVE to drop every minimum-outflow requirement.
            min_outflow=Switch(
                "DESCONSIDERA VAZMIN",
                drop_min_outflow,
                drop_min_outflow is None or drop_min_outflow == 0,
                "minimum outflow (VAZMIN, VAZMINT)",
            ),
            # 0 none, 1 maximum and minimum, 2 maximum only, 3 minimum only.
            turbined_max=Switch(
                "REST. TURBINAMENTO",
                turbining,
                turbining is None or turbining in (1, 2),
                "TURBMAXT records of modif.dat",
            ),
            turbined_min=Switch(
                "REST. TURBINAMENTO",
                turbining,
                turbining is None or turbining in (1, 3),
                "TURBMINT records of modif.dat",
            ),
        )


@dataclass(frozen=True)
class PostStudyFlags:
    """The ``dger.dat`` flags that repeat the last study year in the post-study.

    Not a :class:`Switch`: a flag gates no input, so none emits a
    ``dger-switch-off`` diagnostic.
    """

    cfuga_cmont: bool
    vmaxt: bool
    vmint: bool
    gtmin_gtmax: bool

    @classmethod
    def from_dger(cls, dger: Dger) -> PostStudyFlags:
        def on(field: str) -> bool:
            return _read_line(dger, field) == 1

        return cls(
            cfuga_cmont=on("sazonaliza_cfuga_cmont"),
            vmaxt=on("sazonaliza_vmaxt"),
            vmint=on("sazonaliza_vmint"),
            gtmin_gtmax=on("sazonaliza_gtmin_gtmax"),
        )


def switch_off_diagnostic(
    switch: Switch, plants: Sequence[tuple[int, str]] = ()
) -> Diagnostic:
    """The INFO diagnostic for an input the deck carries but *switch* turns off.

    INFO, not WARNING: NEWAVE's own configuration is being followed, so the
    verdict never turns on it. Emitted wherever the input would have been read,
    with one summary per switch so the sink de-duplicates repeats. *plants* are
    the ``(code, name)`` of the plants whose records the switch drops: they
    become the table and the title's count, never the summary.
    """
    title = f"{switch.ignored} ignored: {switch.label} = {switch.value} in dger.dat"
    return Diagnostic(
        code=SWITCH_OFF_CODE,
        severity=Severity.INFO,
        category=_CATEGORY,
        title=f"{title} ({len(plants)})" if plants else title,
        summary=(
            f"NEWAVE does not consider {switch.ignored} with {switch.label} = "
            f"{switch.value}, so the conversion leaves it out as well."
        ),
        table=(
            DiagnosticTable(
                columns=["Code", "Name"], rows=[list(plant) for plant in plants]
            )
            if plants
            else None
        ),
    )


def switched_off_inputs(files: NewaveFiles, switches: DgerSwitches) -> list[Switch]:
    """The switches that are off while the input they gate is present.

    Minimum outflow needs no file (``hidr.dat`` carries it for every plant);
    the turbining and maximum-outflow switches only matter when ``modif.dat``
    exists, since they gate its dated records. The diversion-channel switch is
    left out: only reading ``modif.dat`` tells whether it carries ``CDESVIO``
    records, so the conversion reports it instead.
    """
    present = {
        "agrint": files.agrint is not None,
        "bombeamento": files.estacao_bombeamento is not None,
        "c_adic": files.c_adic is not None,
        "ghmin": files.ghmin is not None,
        "re_dat": files.re_dat is not None,
        "restricao_eletrica": files.restricao_eletrica is not None,
        "restricao_vazao": files.restricao_vazao is not None,
        "max_outflow": files.modif is not None,
        "min_outflow": True,
        "turbined_max": files.modif is not None,
        "turbined_min": files.modif is not None,
    }
    return [
        getattr(switches, name)
        for name, is_present in present.items()
        if is_present and not getattr(switches, name).on
    ]
