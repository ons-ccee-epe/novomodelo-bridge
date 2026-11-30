"""The LIBs-era electrical-constraint emitter spliced into
``convert_decomp_case`` -- the narrowed ``detect_libs_electrical`` warn and the
census INFO diagnostic. Discovering the file is covered with the rest of file
discovery, in ``tests/decomp/test_files.py``.

Synthetic stub decks only, mirroring the ``test_pipeline`` module's own
``_run_cadastro_pipeline`` convention -- no ``import novomodelo`` at module scope.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.errors import FieldParseError, diagnostic_from_exception
from novomodelo_bridge.core.libs_index import UNREAD_LINES_CODE
from novomodelo_bridge.decomp.bounds_accumulator import BoundContribution
from novomodelo_bridge.decomp.constraint_registers import (
    ConstraintCensus,
    ConstraintRecord,
    ConstraintTerm,
    StageBounds,
)
from novomodelo_bridge.decomp.converters.anticipated import (
    GnlCommitmentModel,
    GnlThermal,
)
from novomodelo_bridge.decomp.converters.libs_electrical import (
    ElectricalRestriction,
    LibsElectricalModel,
)
from novomodelo_bridge.decomp.converters.network import (
    _LINE_BOUNDS_SCHEMA,
    DecompDeficitCurves,
)
from novomodelo_bridge.decomp.converters.thermal import (
    _THERMAL_COST_SCHEMA,
    ThermalBounds,
)
from novomodelo_bridge.decomp.files import DecompFiles
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.pipeline import ConversionReport, _gnl_thermal_codes
from novomodelo_bridge.decomp.temporal import build_operative_calendar
from tests.conftest import make_decomp_case
from tests.decomp.conftest import flat_turbine_limits

# ---------------------------------------------------------------------------
# Tier-1 pipeline wiring -- a fully synthetic mock deck, mirroring
# the ``test_pipeline`` module's ``_run_cadastro_pipeline`` convention.
# ---------------------------------------------------------------------------


def _plant_row(
    name: str, sub: int, jusante: int, vmin: float, vmax: float, posto: int
) -> dict:
    return {
        "nome_usina": name,
        "submercado": sub,
        "codigo_usina_jusante": jusante,
        "posto": posto,
        "desvio": 0,
        "volume_minimo": vmin,
        "volume_maximo": vmax,
        "tipo_regulacao": "M",
        "volume_referencia": vmin + 0.5 * (vmax - vmin),
        "numero_conjuntos_maquinas": 1,
        "maquinas_conjunto_1": 2,
        "vazao_nominal_conjunto_1": 100.0,
        "potencia_nominal_conjunto_1": 50.0,
        "teif": 0.0,
        "ip": 0.0,
        "a0_volume_cota": 100.0,
        "a1_volume_cota": 0.0,
        "a2_volume_cota": 0.0,
        "a3_volume_cota": 0.0,
        "a4_volume_cota": 0.0,
        "a0_cota_area": 1.0,
        "a1_cota_area": 0.0,
        "a2_cota_area": 0.0,
        "a3_cota_area": 0.0,
        "a4_cota_area": 0.0,
        "canal_fuga_medio": 20.0,
        "produtibilidade_especifica": 0.009,
        "tipo_perda": 0,
        "perdas": 0.0,
        "influencia_vertimento_canal_fuga": 1,
    }


def _hidr_frame() -> pd.DataFrame:
    """Two plants, codes 1 and 2, both on bus (submercado) 1, no cascade."""
    df = pd.DataFrame(
        {
            1: _plant_row("PLANT_ONE", 1, 0, 20.0, 100.0, posto=11),
            2: _plant_row("PLANT_TWO", 1, 0, 10.0, 50.0, posto=12),
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _uh_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "codigo_usina": 1,
                "volume_inicial": 50.0,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
                "codigo_ree": 1,
            },
            {
                "codigo_usina": 2,
                "volume_inicial": 50.0,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
                "codigo_ree": 1,
            },
        ]
    )


_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2))
_N_BLOCKS = 3


def _calendar():
    hours = [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
    return build_operative_calendar(date(2026, 7, 18), hours)


def _dp_frame() -> pd.DataFrame:
    """One ``DP`` row per calendar stage, all zero load -- ``build_data_context``
    (Requirement 2) eagerly reads ``DP`` via ``dp_block_loads``
    regardless of whether a restriction's bucket-B side ever references
    ``demanda``/``demanda_sin``, so a valid (if trivial) frame is required
    even for the pure bucket-A restrictions this module's fixtures use."""
    return pd.DataFrame(
        [
            {
                "estagio": stage,
                "codigo_submercado": 1,
                "numero_patamares": _N_BLOCKS,
                "carga_1": 0.0,
                "carga_2": 0.0,
                "carga_3": 0.0,
            }
            for stage in range(1, 4)
        ]
    )


class _MockDadger:
    """Covers only what the real (unmocked) consumers this fixture exercises
    need: ``.tx.taxa``, ``.uh(df=True)``, ``.vi``, ``.vl``/``.vu``/``.va``, ``.ac(...)``, ``.dp(...)``,
    ``.ri(...)``, ``.pq(...)`` -- mirrors the ``test_pipeline`` module's own
    ``_CadastroDadger``, extended for ``build_data_context``'s own reads."""

    class _Tx:
        taxa = 12.0

    class _Data:
        @staticmethod
        def of_type(_register: type) -> list:
            return []

    def __init__(self) -> None:
        self.tx = self._Tx()
        self._uh = _uh_frame()
        self._dp = _dp_frame()
        self.data = self._Data()

    def uh(self, df: bool = False) -> pd.DataFrame:
        return self._uh

    def vi(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ve(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def vl(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def vu(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def va(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ti(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def dp(self, df: bool = False) -> pd.DataFrame:
        return self._dp

    def ri(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ez(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def fp(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def pq(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ac(
        self,
        codigo_usina: int | None = None,
        modificacao: type | None = None,
        df: bool = False,
    ) -> pd.DataFrame | None:
        return None


def _cap_restriction(code: int, plant_code: int, cap: float) -> ElectricalRestriction:
    """A pure bucket-A/constant INEQUACAO restriction (``ger_usih(plant_code)
    <= cap``), active across the whole calendar (no ``habilita``, no
    horizon) -- needs neither ``a_h``/``disp_usih`` resolution nor any
    per-(stage,block) data-context lookup, so it isolates the pipeline's own
    wiring (threading ``id_map``/``context_factory``/``big_m``/
    ``next_generic_id`` correctly) from the emitter's own correctness
    (covered by the ``test_libs_electrical_emit`` module)."""
    return ElectricalRestriction(
        code=code,
        lhs=f"ger_usih({plant_code})",
        operator="<=",
        rhs=str(cap),
        is_formula=False,
        limits={},
        overrides=(),
    )


def _libs_model() -> LibsElectricalModel:
    return LibsElectricalModel(
        expressions={},
        aliases={},
        restrictions={
            601: _cap_restriction(601, plant_code=1, cap=500.0),
            602: _cap_restriction(602, plant_code=2, cap=300.0),
        },
        rules={},
    )


def _re_record() -> ConstraintRecord:
    """A multi-term RE record (never lowers to a bound) so
    ``emit_re_generics`` emits exactly one id ahead of the LIBs-electrical
    ones -- proves the shared allocator, not just the LIBs link in
    isolation."""
    return ConstraintRecord(
        family="RE",
        constraint_id=901,
        stage_start=0,
        stage_end=2,
        terms=(
            ConstraintTerm(code=1, coefficient=1.0, variable="generation"),
            ConstraintTerm(code=2, coefficient=1.0, variable="generation"),
        ),
        bounds={
            stage: StageBounds(lower=(None,) * _N_BLOCKS, upper=(100.0,) * _N_BLOCKS)
            for stage in range(3)
        },
        per_block=True,
    )


def _run_libs_pipeline(
    tmp_path: Path,
    *,
    libs_restricao_eletrica: Path | None = None,
    libs_restricoes: object | None = None,
    libs_electrical_model: object | None = None,
    detect_libs_electrical_return: dx.Diagnostic | None = None,
    to_generic: tuple[ConstraintRecord, ...] = (),
    diagnostics_out: list[dx.Diagnostic] | None = None,
    report_out: list[ConversionReport] | None = None,
) -> Path:
    """Run ``convert_decomp_case`` against a fully synthetic mock deck,
    patching every converter not under test to a canned return
    value -- mirrors the ``test_pipeline`` module's
    ``_run_cadastro_pipeline`` (duplicated rather than imported, per this
    codebase's own convention of copying a fixture verbatim
    across test modules).

    *libs_restricao_eletrica*/*libs_electrical_model* control
    ``files.libs_restricao_eletrica`` and the (patched)
    ``read_libs_electrical`` return value; *libs_restricoes* is the parsed
    file, a reader with no lines by default; *detect_libs_electrical_return*
    controls the (patched) flat presence-detection diagnostic, independent
    of whether the model itself converted -- so a test can prove the
    pipeline suppresses it even when it WOULD have fired.
    """
    from novomodelo_bridge.decomp import pipeline as decomp_pipeline

    files = DecompFiles(
        revision="rv0",
        dadger=Path("unused/dadger.rv0"),
        vazoes=Path("unused/vazoes.rv0"),
        hidr=Path("unused/hidr.dat"),
        dadgnl=None,
        renovaveis=None,
        polinjus=None,
        libs_restricao_eletrica=libs_restricao_eletrica,
    )
    dadger = _MockDadger()
    hidr = _hidr_frame()
    calendar = _calendar()
    case = make_decomp_case(
        files,
        dadger=dadger,
        hidr=hidr,
        id_map=_ID_MAP,
        calendar=calendar,
        renovaveis=None,
        dadgnl=None,
        polinjus=None,
        libs_restricao_eletrica=(
            SimpleNamespace(data=[])
            if libs_restricoes is None
            else libs_restricoes
            if libs_restricao_eletrica is not None
            else None
        ),
    )

    productivity_table = pa.table(
        {"equivalent_productivity_mw_per_m3s": pa.array([0.5, 0.6], type=pa.float64())}
    )
    load_stats_table = pa.table(
        {
            "bus_id": pa.array([0, 0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1, 2], type=pa.int32()),
            "mean_mw": pa.array([10.0, 10.0, 10.0], type=pa.float64()),
        }
    )
    ncs_stats_table = pa.table(
        {
            "ncs_id": pa.array([0, 0, 0], type=pa.int32()),
            "stage_id": pa.array([0, 1, 2], type=pa.int32()),
            "mean": pa.array([5.0, 5.0, 5.0], type=pa.float64()),
        }
    )
    external_inflow_table = pa.table(
        {
            "hydro_id": pa.array([], type=pa.int32()),
            "stage_id": pa.array([], type=pa.int32()),
            "scenario_id": pa.array([], type=pa.int32()),
            "value_m3s": pa.array([], type=pa.float64()),
        }
    )
    baseline_hydro_bounds = [
        BoundContribution(
            family="hydro",
            entity_id=0,
            stage_id=0,
            block_id=None,
            axis="outflow",
            lower=5.0,
            upper=None,
            contributor="RQ",
        )
    ]

    patches: dict[str, object] = {
        "novomodelo_bridge.decomp.pipeline.DecompCase.from_directory": case,
        "novomodelo_bridge.decomp.pipeline.Vazoes.read": object(),
        "novomodelo_bridge.decomp.pipeline.scenarios_conv.terminal_fan_probabilities": [
            1.0
        ],
        "novomodelo_bridge.decomp.pipeline.config_conv.convert_config": {},
        "novomodelo_bridge.decomp.pipeline.network_conv.deficit_curves": (
            DecompDeficitCurves(subsystems=(), max_cost=0.0)
        ),
        "novomodelo_bridge.decomp.pipeline"
        ".hydro_conv.convert_energy_productivity": productivity_table,
        "novomodelo_bridge.decomp.pipeline.network_conv.convert_buses": {"buses": []},
        "novomodelo_bridge.decomp.pipeline.network_conv.convert_lines": (
            {"lines": []},
            _LINE_BOUNDS_SCHEMA.empty_table(),
        ),
        "novomodelo_bridge.decomp.pipeline.network_conv.convert_pumping_stations": {
            "pumping_stations": []
        },
        "novomodelo_bridge.decomp.pipeline.thermal_conv.convert_thermals": {
            "thermals": []
        },
        "novomodelo_bridge.decomp.pipeline.ncs_conv.convert_non_controllable_sources": {
            "non_controllable_sources": []
        },
        "novomodelo_bridge.decomp.pipeline"
        ".scenarios_conv.convert_external_inflows": external_inflow_table,
        "novomodelo_bridge.decomp.pipeline"
        ".scenarios_conv.convert_recent_observation_windows": [],
        "novomodelo_bridge.decomp.pipeline.load_conv.dp_block_loads": {},
        "novomodelo_bridge.decomp.pipeline.load_conv.convert_load_stats": load_stats_table,
        "novomodelo_bridge.decomp.pipeline.load_conv.convert_load_factors": {},
        "novomodelo_bridge.decomp.pipeline.ncs_conv.convert_ncs_stats": ncs_stats_table,
        "novomodelo_bridge.decomp.pipeline.ncs_conv.convert_ncs_factors": {},
        "novomodelo_bridge.decomp.pipeline.thermal_conv.convert_thermal_bounds": (
            ThermalBounds(generation=[], cost=_THERMAL_COST_SCHEMA.empty_table())
        ),
        "novomodelo_bridge.decomp.pipeline"
        ".bounds_conv.convert_hydro_bounds": baseline_hydro_bounds,
        "novomodelo_bridge.decomp.pipeline.hydro_conv.convert_hydro_group_availability": {},
        "novomodelo_bridge.decomp.pipeline.scenarios_conv.expected_incremental_inflows": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.tailrace_families": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.stage_availability_factors": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.compute_turbine_limits": (
            flat_turbine_limits(_ID_MAP, len(case.calendar))
        ),
        "novomodelo_bridge.decomp.pipeline.contracts_conv.read_contracts": [],
        "novomodelo_bridge.decomp.pipeline.constraint_registers.read_constraints": (
            ConstraintCensus(by_family={}, to_bounds=(), to_generic=to_generic)
        ),
        "novomodelo_bridge.decomp.pipeline.network_conv.pumping_station_id_map": {},
        "novomodelo_bridge.decomp.pipeline.thermal_conv.ct_submarkets": {},
        "novomodelo_bridge.decomp.pipeline"
        ".constraint_registers.detect_unconverted_rha": None,
        "novomodelo_bridge.decomp.pipeline.constraint_registers.detect_libs_electrical": (
            detect_libs_electrical_return
        ),
        "novomodelo_bridge.decomp.pipeline.libs_electrical_conv.read_libs_electrical": (
            libs_electrical_model
        ),
    }
    with ExitStack() as stack:
        for target, value in patches.items():
            stack.enter_context(patch(target, return_value=value))
        dst = tmp_path / "case"
        report = decomp_pipeline.convert_decomp_case(Path("unused-src"), dst)
    if diagnostics_out is not None:
        diagnostics_out.extend(report.diagnostics)
    if report_out is not None:
        report_out.append(report)
    return dst


class TestLibsElectricalPipelineWiring:
    def test_converted_restrictions_follow_the_links_with_dense_ids(
        self, tmp_path: Path
    ) -> None:
        """A stub deck whose ``read_libs_electrical`` yields a model
        with convertible restrictions gets ``LIBS_ELEC_<code>`` constraints
        appended AFTER the (empty here) RHQ/RHV/RHE links, sharing the
        allocator with a synthetic RE record so the id space never
        collides."""
        dst = _run_libs_pipeline(
            tmp_path,
            libs_restricao_eletrica=Path("unused/lib_restricao-eletrica-especial.csv"),
            libs_electrical_model=_libs_model(),
            to_generic=(_re_record(),),
        )

        doc = json.loads(
            (dst / "constraints" / "generic_constraints.json").read_text(
                encoding="utf-8"
            )
        )
        names = [c["name"] for c in doc["constraints"]]
        assert names == ["RE_901", "LIBS_ELEC_601", "LIBS_ELEC_602"]
        ids = [c["id"] for c in doc["constraints"]]
        assert sorted(ids) == list(range(3))
        assert len(set(ids)) == 3

        bounds_table = pq.read_table(
            dst / "constraints" / "generic_constraint_bounds.parquet"
        )
        libs_ids = {ids[1], ids[2]}
        libs_rows = [
            row for row in bounds_table.to_pylist() if row["constraint_id"] in libs_ids
        ]
        assert libs_rows

    def test_no_entry_emits_no_constraint_and_no_diagnostic(
        self, tmp_path: Path
    ) -> None:
        """No ``RESTRICAO-ELETRICA-ESPECIAL`` entry -- no electrical
        constraint emitted and no libs diagnostic produced."""
        diagnostics_out: list[dx.Diagnostic] = []
        dst = _run_libs_pipeline(
            tmp_path,
            libs_restricao_eletrica=None,
            libs_electrical_model=None,
            detect_libs_electrical_return=None,
            diagnostics_out=diagnostics_out,
        )

        assert not (dst / "constraints" / "generic_constraints.json").exists()
        assert not (dst / "constraints" / "generic_constraint_bounds.parquet").exists()
        codes = {d.code for d in diagnostics_out}
        assert "decomp-libs-electrical-present" not in codes
        assert "decomp-libs-electrical-converted" not in codes

    def test_short_form_only_entry_still_warns(self, tmp_path: Path) -> None:
        """The entry is present but ``read_libs_electrical`` returns
        ``None`` (short-form-only) -- the warning is still emitted."""
        canned_warning = dx.Diagnostic(
            code="decomp-libs-electrical-present",
            severity=dx.Severity.WARNING,
            category="Special constraints",
            title="LIBs electrical constraints present",
            summary="synthetic short-form-only finding",
        )
        diagnostics_out: list[dx.Diagnostic] = []
        _run_libs_pipeline(
            tmp_path,
            libs_restricao_eletrica=Path("unused/lib_restricao-eletrica-especial.csv"),
            libs_electrical_model=None,
            detect_libs_electrical_return=canned_warning,
            diagnostics_out=diagnostics_out,
        )

        codes = {d.code for d in diagnostics_out}
        assert "decomp-libs-electrical-present" in codes
        assert "decomp-libs-electrical-converted" not in codes

    def test_census_info_replaces_the_warning_for_the_converted_subset(
        self, tmp_path: Path
    ) -> None:
        """Exactly one INFO census diagnostic reporting the converted
        count and per-reason deferred counts, and NO
        ``decomp-libs-electrical-present`` WARNING for the converted subset
        -- even though ``detect_libs_electrical`` is stubbed to return one,
        proving the pipeline itself suppresses it rather than it merely
        being absent by coincidence."""
        would_have_warned = dx.Diagnostic(
            code="decomp-libs-electrical-present",
            severity=dx.Severity.WARNING,
            category="Special constraints",
            title="LIBs electrical constraints present",
            summary="would fire if not suppressed",
        )
        diagnostics_out: list[dx.Diagnostic] = []
        _run_libs_pipeline(
            tmp_path,
            libs_restricao_eletrica=Path("unused/lib_restricao-eletrica-especial.csv"),
            libs_electrical_model=_libs_model(),
            detect_libs_electrical_return=would_have_warned,
            diagnostics_out=diagnostics_out,
        )

        census = [
            d for d in diagnostics_out if d.code == "decomp-libs-electrical-converted"
        ]
        assert len(census) == 1
        [diagnostic] = census
        assert diagnostic.severity is dx.Severity.INFO
        assert diagnostic.table is not None
        counts = {str(label): count for label, count in diagnostic.table.rows}
        assert counts["Converted"] == 2
        assert counts["Left out: never active"] == 0
        assert counts["Left out: no case variable for a term"] == 0
        assert counts["Left out: data term not evaluated"] == 0
        assert counts["Left out: undeclared name"] == 0

        assert "decomp-libs-electrical-present" not in {d.code for d in diagnostics_out}

    def test_a_malformed_formula_is_a_field_parse_error_on_the_libs_file(
        self, tmp_path: Path
    ) -> None:
        libs_file = Path("unused/lib_restricao-eletrica-especial.csv")
        restriction = replace(_cap_restriction(603, plant_code=1, cap=500.0), lhs="(")
        model = replace(_libs_model(), restrictions={603: restriction})

        with pytest.raises(
            FieldParseError, match="restriction 603 is malformed"
        ) as err:
            _run_libs_pipeline(
                tmp_path,
                libs_restricao_eletrica=libs_file,
                libs_electrical_model=model,
            )

        assert err.value.path == str(libs_file)
        assert err.value.field == "RESTRICAO-ELETRICA-INEQUACAO"
        diagnostic = diagnostic_from_exception(err.value, context="convert")
        assert diagnostic.code == "source-field-parse"

    # ---------------------------------------------------------------------------
    # _gnl_thermal_codes -- which LIBs ger_usit codes are commanded GNL data
    # ---------------------------------------------------------------------------

    def test_lines_the_reader_keeps_as_text_are_warned(self, tmp_path: Path) -> None:
        from idecomp.libs.restricoes import Restricoes

        libs_file = tmp_path / "lib_restricao-eletrica-especial.csv"
        libs_file.write_text(
            "& comentario\n\nrestricao-eletrica-formula; 1; ger_usih(1)\n",
            encoding="utf-8",
        )
        diagnostics_out: list[dx.Diagnostic] = []
        _run_libs_pipeline(
            tmp_path,
            libs_restricao_eletrica=libs_file,
            libs_restricoes=Restricoes.read(str(libs_file)),
            diagnostics_out=diagnostics_out,
        )

        [unread] = [d for d in diagnostics_out if d.code == UNREAD_LINES_CODE]
        assert unread.severity is dx.Severity.WARNING
        assert unread.table is not None
        assert unread.table.rows == [["restricao-eletrica-formula; 1; ger_usih(1)"]]


def _gnl_registry(*codes: int) -> GnlCommitmentModel:
    return GnlCommitmentModel(
        thermals=tuple(GnlThermal(code, f"GNL {code}", 1) for code in codes),
        commitments={},
        weeks_per_month={},
        nl_lag_months={},
        tg=pd.DataFrame(),
    )


def test_gnl_thermal_codes_are_the_tg_registry_codes() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1, 13))
    assert _gnl_thermal_codes(_gnl_registry(86, 224), id_map) == {86, 224}
    assert _gnl_thermal_codes(None, id_map) == frozenset()


def test_gnl_thermal_codes_shared_with_ct_raises() -> None:
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(1, 86))
    with pytest.raises(ValueError, match=r"\[86\] are declared both"):
        _gnl_thermal_codes(_gnl_registry(86, 224), id_map)
