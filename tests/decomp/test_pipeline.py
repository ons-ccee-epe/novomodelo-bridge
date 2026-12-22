"""Tests for the DECOMP scenario emitters, pipeline, and CLI command."""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from novomodelo_bridge.cli import app
from novomodelo_bridge.core.bus_deficit import (
    BusDeficitCurve,
    bus_deficit_override_table,
)
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, collect
from novomodelo_bridge.core.errors import (
    EmissionCheckError,
    FieldParseError,
    UnsupportedSourceError,
    diagnostic_from_exception,
)
from novomodelo_bridge.decomp.bounds_accumulator import (
    BoundContribution,
    ResolvedRow,
    resolve,
)
from novomodelo_bridge.decomp.constraint_registers import (
    ConstraintCensus,
    ConstraintRecord,
    ConstraintTerm,
    HeMeta,
    StageBounds,
)
from novomodelo_bridge.decomp.converters.anticipated import GnlEmission
from novomodelo_bridge.decomp.converters.cadastro import (
    CadastroResolutionReport,
    DiversionChannel,
    EffectiveCadastro,
    OutOfHorizon,
    ac_overrides_deferred_diagnostic,
    monthly_reference_volumes,
    plant_stage_volumes,
    stage_level_volumes,
)
from novomodelo_bridge.decomp.converters.fpha import fpha_config, volume_window_rule
from novomodelo_bridge.decomp.converters.hydro import (
    TurbineLimits,
    convert_production_models,
)
from novomodelo_bridge.decomp.converters.network import (
    _LINE_BOUNDS_SCHEMA,
    DecompDeficitCurves,
)
from novomodelo_bridge.decomp.converters.thermal import (
    _THERMAL_COST_SCHEMA,
    ThermalBounds,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.pipeline import (
    ConversionReport,
    DecompCaseArtifacts,
    DiversionChannels,
    _base_diversion_channels,
    _bound_entity,
    _cadastro_overrides_diagnostic,
    _close_diversion,
    _convert_config_and_stages,
    _couple_diversion_channels,
    _diversion_channel_dropped_diagnostic,
    _diversion_channels,
    _evaporation_volumes,
    _fpha_stage_models,
    _keep_soft_conflicts,
    _KeptConflict,
    _PenaltyOverrideArtifacts,
    _read_constraint_census,
    _released_runofriver_codes,
    _stage_level_constant_models,
)
from novomodelo_bridge.decomp.scenarios import (
    convert_external_inflows,
    convert_inflow_stats_identity,
    convert_scenario_probabilities,
    deterministic_external_scenarios,
    inflow_history_absent_diagnostic,
    terminal_fan_probabilities,
)
from novomodelo_bridge.decomp.temporal import OperativeStage, build_operative_calendar
from novomodelo_bridge.novomodelo import schemas as novomodelo_schemas
from novomodelo_bridge.novomodelo.case_writer import (
    DEFAULT_FLOAT_DIGITS,
    CaseWriter,
    round_floats,
)
from tests.conftest import _FakeDadger, make_decomp_case
from tests.decomp.conftest import flat_turbine_limits
from tests.decomp.test_constraint_registers import (
    _coeff,
    _decl,
    _ft,
    _lu,
    _qdef_ceiling_and_floor,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from idecomp.decomp import Dadger, Vazoes

    from novomodelo_bridge.decomp.case import DecompCase

_ID_MAP = DecompIdMap(
    bus_codes=(1, 2),
    bus_names=("SE", "S"),
    hydro_codes=(1, 2),
)


def _calendar():
    hours = [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
    return build_operative_calendar(date(2026, 7, 18), hours)


def _scenario_case():
    """A ``DecompCase`` carrying only ``calendar`` — the sole cached slot
    ``convert_external_inflows``/``convert_inflow_stats_identity`` read."""
    return make_decomp_case(Path("unused"), calendar=_calendar())


def _hidr_frame() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            1: {"posto": 11, "codigo_usina_jusante": 2},
            2: {"posto": 12, "codigo_usina_jusante": 0},
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _effective_no_override(hidr: pd.DataFrame) -> EffectiveCadastro:
    """``convert_external_inflows`` now takes the effective
    cadastro, not the bare ``hidr`` frame; every call site in this module
    that carries no ``AC NUMJUS``/``NUMPOS`` override wraps *hidr* through
    this — the resulting downstream/gauge reads fall through to *hidr*
    unchanged (see the ``test_cadastro_topology`` module for the
    override-bearing cases).
    """
    return EffectiveCadastro(base=hidr, n_stages=len(_calendar()), stage_varying={})


class _StubVazoes:
    def __init__(self) -> None:
        self.previsoes = pd.DataFrame(
            [
                {"estagio": 1, "11": 100.0, "12": 150.0},
                {"estagio": 2, "11": 110.0, "12": 160.0},
            ]
        )
        self.cenarios_gerados = pd.DataFrame(
            [
                {"estagio": 3, "cenario": 1, "11": 90.0, "12": 140.0},
                {"estagio": 3, "cenario": 2, "11": 120.0, "12": 180.0},
            ]
        )
        self.previsoes_com_postos_artificiais = None
        self.cenarios_calculados_com_postos_artificiais = None
        self.probabilidades = pd.DataFrame(
            [
                {"estagio": 1, "no": 1, "cenario": 1, "probabilidade": 1.0},
                {"estagio": 2, "no": 2, "cenario": 1, "probabilidade": 1.0},
                {"estagio": 3, "no": 3, "cenario": 1, "probabilidade": 0.6},
                {"estagio": 3, "no": 4, "cenario": 2, "probabilidade": 0.4},
            ]
        )


class TestScenarioEmitters:
    def test_external_inflows_are_incremental(self) -> None:
        hidr = _hidr_frame()
        table = convert_external_inflows(
            _scenario_case(),
            _ID_MAP,
            vazoes=_StubVazoes(),
            effective=_effective_no_override(hidr),
        ).to_pandas()
        # 4 tree nodes × 2 hydros.
        assert len(table) == 8
        trunk = table[(table["stage_id"] == 0) & (table["hydro_id"] == 2)]
        # DECOMP's inflow file is already incremental per gauge column, so
        # plant 2's value passes through directly (no upstream subtraction).
        assert trunk["value_m3s"].iloc[0] == pytest.approx(150.0)
        fan = table[(table["stage_id"] == 2) & (table["scenario_id"] == 1)]
        assert fan[fan["hydro_id"] == 1]["value_m3s"].iloc[0] == pytest.approx(120.0)
        assert fan[fan["hydro_id"] == 2]["value_m3s"].iloc[0] == pytest.approx(180.0)

    def test_negative_incremental_inflows_are_kept_and_reported(self) -> None:
        hidr = _hidr_frame().assign(nome_usina=["ALFA", "BETA"])
        vazoes = _StubVazoes()
        vazoes.previsoes.loc[0, "12"] = -2.0
        vazoes.cenarios_gerados.loc[:, "12"] = [-4.0, -1.0]
        with collect() as collected:
            table = convert_external_inflows(
                _scenario_case(),
                _ID_MAP,
                vazoes=vazoes,
                effective=_effective_no_override(hidr),
            ).to_pandas()

        beta = table[table["hydro_id"] == 2].sort_values(["stage_id", "scenario_id"])
        assert beta["value_m3s"].tolist() == [-2.0, 160.0, -4.0, -1.0]
        [diagnostic] = [
            d for d in collected if d.code == "decomp-negative-incremental-inflows"
        ]
        assert diagnostic.severity is Severity.WARNING
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [
            [2, "BETA", 12, 0, 1, -2.0],
            [2, "BETA", 12, 2, 2, -4.0],
        ]
        text = " ".join([diagnostic.summary, *diagnostic.notes])
        for leak in ("docs/", "plans/", "~/git", "ticket-", "epic-", "_"):
            assert leak not in text

    def test_non_negative_inflows_emit_no_negative_inflow_warning(self) -> None:
        with collect() as collected:
            convert_external_inflows(
                _scenario_case(),
                _ID_MAP,
                vazoes=_StubVazoes(),
                effective=_effective_no_override(
                    _hidr_frame().assign(nome_usina=["ALFA", "BETA"])
                ),
            )
        assert not [
            d for d in collected if d.code == "decomp-negative-incremental-inflows"
        ]

    def test_inflow_history_absent_diagnostic_is_an_info_that_says_why(self) -> None:
        diagnostic = inflow_history_absent_diagnostic()

        assert diagnostic.code == "decomp-inflow-history-absent"
        assert diagnostic.severity is Severity.INFO
        assert diagnostic.category == "Inflow scenarios"
        assert diagnostic.table is None
        assert diagnostic.remediation is None
        assert "the results do not change" in diagnostic.summary
        for leak in ("zero", "recent_observations", "recent_inflows"):
            assert leak not in diagnostic.summary

    def test_identity_stats(self) -> None:
        stats = convert_inflow_stats_identity(_scenario_case(), _ID_MAP).to_pandas()
        assert len(stats) == 2 * 3
        assert set(stats["mean_m3s"]) == {0.0}
        assert set(stats["std_m3s"]) == {1.0}

    def test_deterministic_external_scenarios_replicate_across_columns(self) -> None:
        stats = pa.table(
            {
                "ncs_id": pa.array([0, 0, 1, 1], type=pa.int32()),
                "stage_id": pa.array([0, 1, 0, 1], type=pa.int32()),
                "mean": pa.array([0.5, 0.6, 0.7, 0.8], type=pa.float64()),
            }
        )
        # Trunk stage 0 -> 1 column; terminal stage 1 -> a 3-member fan.
        out = deterministic_external_scenarios(
            stats,
            entity_column="ncs_id",
            value_in="mean",
            value_out="value",
            scenario_counts=[1, 3],
        ).to_pandas()
        # stage 0: 2 entities × 1 col; stage 1: 2 entities × 3 cols.
        assert len(out) == 2 + 6
        fan = out[(out["stage_id"] == 1) & (out["ncs_id"] == 0)].sort_values(
            "scenario_id"
        )
        assert list(fan["scenario_id"]) == [0, 1, 2]
        assert list(fan["value"]) == [0.6, 0.6, 0.6]

    def test_probabilities_shape_and_sums(self) -> None:
        table = convert_scenario_probabilities(_StubVazoes(), _calendar()).to_pandas()
        sums = table.groupby("stage_id")["probability"].sum()
        assert sums.tolist() == pytest.approx([1.0, 1.0, 1.0])
        assert table["scenario_id"].min() == 0

    def test_bad_probability_sum_raises(self) -> None:
        vazoes = _StubVazoes()
        vazoes.probabilidades.loc[3, "probabilidade"] = 0.3
        with pytest.raises(ValueError, match="sum"):
            convert_scenario_probabilities(vazoes, _calendar())

    def test_terminal_fan_probabilities_ordered(self) -> None:
        # Terminal (1-based stage 3) fan: cenario 1 -> 0.6, cenario 2 -> 0.4,
        # returned ordered by 0-based scenario id.
        probs = terminal_fan_probabilities(_StubVazoes(), _calendar())
        assert probs == pytest.approx([0.6, 0.4])

    def test_terminal_fan_probabilities_bad_sum_raises(self) -> None:
        vazoes = _StubVazoes()
        vazoes.probabilidades.loc[3, "probabilidade"] = 0.3  # terminal sums 0.9
        with pytest.raises(ValueError, match="sum"):
            terminal_fan_probabilities(vazoes, _calendar())

    def test_branching_trunk_raises(self) -> None:
        # A trunk stage (2) that branches into two scenarios is DECOMP's
        # growing tree, which the terminal-fan model cannot represent.
        vazoes = _StubVazoes()
        vazoes.probabilidades = pd.concat(
            [
                vazoes.probabilidades,
                pd.DataFrame(
                    [{"estagio": 2, "no": 5, "cenario": 2, "probabilidade": 1.0}]
                ),
            ],
            ignore_index=True,
        )
        with pytest.raises(
            UnsupportedSourceError,
            match=r"branches the inflow scenario tree at stages 2 \(counted from 1\)",
        ) as raised:
            terminal_fan_probabilities(vazoes, _calendar())
        assert (raised.value.path, raised.value.field) == (
            "vazoes.rvN",
            "probabilidades cenario",
        )

    def test_multi_month_external_inflows(self) -> None:
        """Multi-month deck: weekly stages from previsoes, monthly trunk +
        terminal fan from cenarios_gerados."""
        # 3 weekly (168 h each) + 1 monthly trunk (648 h) + 1 terminal (744 h).
        # Same calendar shape as TestBuildOperativeCalendar.test_multi_month_deterministic_trunk.
        hours = (
            [[24.0, 64.0, 80.0]] * 3 + [[216.0, 216.0, 216.0]] + [[248.0, 248.0, 248.0]]
        )
        calendar = build_operative_calendar(date(2026, 3, 14), hours)
        case = make_decomp_case(Path("unused"), calendar=calendar)

        hidr = _hidr_frame()
        effective = EffectiveCadastro(
            base=hidr, n_stages=len(calendar), stage_varying={}
        )

        class _MultiMonthVazoes:
            # Weekly stages 1-3 from previsoes
            previsoes = pd.DataFrame(
                [
                    {"estagio": 1, "11": 100.0, "12": 150.0},
                    {"estagio": 2, "11": 110.0, "12": 160.0},
                    {"estagio": 3, "11": 120.0, "12": 170.0},
                ]
            )
            # Monthly stages 4 (trunk) and 5 (terminal fan) from cenarios_gerados
            cenarios_gerados = pd.DataFrame(
                [
                    {"estagio": 4, "cenario": 1, "11": 80.0, "12": 130.0},  # trunk
                    {"estagio": 5, "cenario": 1, "11": 90.0, "12": 140.0},  # fan
                    {"estagio": 5, "cenario": 2, "11": 95.0, "12": 145.0},  # fan
                ]
            )
            previsoes_com_postos_artificiais = None
            cenarios_calculados_com_postos_artificiais = None

        table = convert_external_inflows(
            case,
            _ID_MAP,
            vazoes=_MultiMonthVazoes(),
            effective=effective,
        ).to_pandas()

        # 5 stages: 3 weekly (1 scenario each) + 1 monthly trunk (1 scenario) +
        # 1 terminal (2 scenarios) = (3+1)*2 hydros + 2 scenarios * 2 hydros = 12
        assert len(table) == 12

        # Weekly stage 0, scenario 0, hydro 2 → 150.0
        weekly = table[(table["stage_id"] == 0) & (table["hydro_id"] == 2)]
        assert weekly["value_m3s"].iloc[0] == pytest.approx(150.0)

        # Monthly trunk stage 3, scenario 0, hydro 1 → 80.0
        trunk = table[(table["stage_id"] == 3) & (table["scenario_id"] == 0)]
        assert trunk[trunk["hydro_id"] == 1]["value_m3s"].iloc[0] == pytest.approx(80.0)

        # Terminal fan stage 4, scenario 1, hydro 2 → 145.0
        fan = table[(table["stage_id"] == 4) & (table["scenario_id"] == 1)]
        assert fan[fan["hydro_id"] == 2]["value_m3s"].iloc[0] == pytest.approx(145.0)

    def test_monthly_trunk_scenario_against_its_probabilities_raises(self) -> None:
        hours = (
            [[24.0, 64.0, 80.0]] * 3 + [[216.0, 216.0, 216.0]] + [[248.0, 248.0, 248.0]]
        )
        calendar = build_operative_calendar(date(2026, 3, 14), hours)

        class _BranchingTrunkVazoes:
            previsoes = pd.DataFrame(
                [{"estagio": stage, "11": 100.0, "12": 150.0} for stage in (1, 2, 3)]
            )
            cenarios_gerados = pd.DataFrame(
                [
                    {"estagio": 4, "cenario": 2, "11": 80.0, "12": 130.0},
                    {"estagio": 5, "cenario": 1, "11": 90.0, "12": 140.0},
                ]
            )
            previsoes_com_postos_artificiais = None
            cenarios_calculados_com_postos_artificiais = None

        with pytest.raises(
            FieldParseError, match="monthly stage 4 .*inflow scenario 2"
        ) as raised:
            convert_external_inflows(
                make_decomp_case(Path("unused"), calendar=calendar),
                _ID_MAP,
                vazoes=_BranchingTrunkVazoes(),
                effective=EffectiveCadastro(
                    base=_hidr_frame(), n_stages=len(calendar), stage_varying={}
                ),
            )
        assert (raised.value.path, raised.value.field) == (
            "vazoes.rvN",
            "cenarios_gerados cenario",
        )

    def test_pre_terminal_fan_raises(self) -> None:
        vazoes = _StubVazoes()
        vazoes.cenarios_gerados.loc[0, "estagio"] = 2
        with pytest.raises(ValueError, match="outside the monthly range"):
            convert_external_inflows(
                _scenario_case(),
                _ID_MAP,
                vazoes=vazoes,
                effective=_effective_no_override(_hidr_frame()),
            )


class TestPipeline:
    def test_missing_deck_raises(self, tmp_path: Path) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        with pytest.raises(FileNotFoundError, match="caso.dat"):
            convert_decomp_case(tmp_path, tmp_path / "out")

    def test_failure_hands_earlier_diagnostics_to_the_callers_sink(
        self,
        decomp_mini_deck: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from novomodelo_bridge.core import diagnostics as dx
        from novomodelo_bridge.decomp.converters import cadastro
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        src = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, src)
        dadger = src / "dadger.rv2"
        lines = dadger.read_bytes().split(b"\n")
        assert lines[6].startswith(b"TE")
        lines[6] = lines[6].rstrip(b"\r") + b"\t"
        dadger.write_bytes(b"\n".join(lines))

        def fail(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("cadastro resolution failed")

        monkeypatch.setattr(cadastro, "build_effective_cadastro", fail)
        with (
            dx.collect() as outer,
            pytest.raises(RuntimeError, match="cadastro resolution failed"),
        ):
            convert_decomp_case(src, tmp_path / "out")

        tab = [d for d in outer if d.code == "source-tab-character"]
        assert len(tab) == 1 and tab[0].table is not None
        assert tab[0].table.rows == [["dadger.rv2", "7"]]

    def test_discover_decomp_files_no_caso_raises_source_file_error(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.core.errors import SourceFileError
        from novomodelo_bridge.decomp.files import discover_decomp_files

        with pytest.raises(SourceFileError) as excinfo:
            discover_decomp_files(tmp_path)

        exc = excinfo.value
        assert isinstance(exc, FileNotFoundError)
        assert exc.path == str(tmp_path)
        assert exc.field == "caso.dat"
        assert "caso.dat" in str(exc)

    def test_discover_decomp_files_no_dadger_raises_source_file_error(
        self, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.core.errors import SourceFileError
        from novomodelo_bridge.decomp.files import discover_decomp_files

        (tmp_path / "caso.dat").write_text("rv0\n", encoding="latin-1")

        with pytest.raises(SourceFileError) as excinfo:
            discover_decomp_files(tmp_path)

        exc = excinfo.value
        assert isinstance(exc, FileNotFoundError)
        assert exc.path == str(tmp_path)
        assert exc.field == "dadger"
        assert "no dadger* file found" in str(exc)


class TestPhaseLabels:
    """``DECOMP_CONVERSION_PHASE_LABELS`` + the
    ``on_phase`` progress callback, mirroring the source model's own
    ``CONVERSION_PHASE_LABELS``/``on_phase`` wiring."""

    def test_decomp_conversion_phase_labels_is_the_expected_tuple(self) -> None:
        from novomodelo_bridge.decomp.pipeline import DECOMP_CONVERSION_PHASE_LABELS

        assert DECOMP_CONVERSION_PHASE_LABELS == (
            "Discovering deck",
            "Converting entities",
            "Converting scenarios",
            "Resolving bounds",
            "Converting constraints",
            "Writing outputs",
        )


class TestDecompCaseArtifacts:
    """The bundle ``_discover``/``_convert_core_entities``/
    ``_convert_scenarios`` thread across the discovery/entity/scenario phases,
    and the still-inline bounds/constraints/write phases read back off — must
    carry every field those five functions (plus the FCF importer,
    which reads ``config``) depend on."""

    def test_field_contract(self) -> None:
        field_names = {f.name for f in dataclasses.fields(DecompCaseArtifacts)}
        assert {
            "case",
            "id_map",
            "dadger",
            "calendar",
            "vazoes",
            "effective",
            "fan_probabilities",
            "tx",
            "config",
            "stages_dict",
            "hydros_dict",
            "thermals_dict",
            "buses_doc",
            "lines_doc",
            "line_bounds",
            "deficit_cost",
            "penalty_overrides",
            "fpha_codes",
        } <= field_names

        # _discover's own fields are required (no default); every later-phase
        # field defaults to None until _convert_core_entities/_convert_scenarios
        # populate it.
        artifacts = DecompCaseArtifacts(
            case=cast("DecompCase", object()),
            id_map=_ID_MAP,
            dadger=cast("Dadger", object()),
            calendar=[],
            vazoes=cast("Vazoes", object()),
            effective=cast("EffectiveCadastro", object()),
            stage_volumes={},
            fan_probabilities=[1.0],
            tx=0.1,
        )
        assert artifacts.config is None
        assert artifacts.stages_dict is None
        assert artifacts.hydros_dict is None
        assert artifacts.thermals_dict is None
        assert artifacts.lines_doc is None
        assert artifacts.line_bounds is None
        assert artifacts.penalty_overrides is None

        artifacts.config = {"a": 1}
        artifacts.stages_dict = {"stages": []}
        artifacts.hydros_dict = {"hydros": []}
        artifacts.thermals_dict = {"thermals": []}
        artifacts.lines_doc = {"lines": []}
        artifacts.line_bounds = pa.table({"line_id": pa.array([], type=pa.int32())})
        assert isinstance(artifacts.config, dict)
        assert isinstance(artifacts.stages_dict, dict)
        assert isinstance(artifacts.hydros_dict, dict)
        assert isinstance(artifacts.thermals_dict, dict)
        assert isinstance(artifacts.id_map, DecompIdMap)
        assert isinstance(artifacts.lines_doc, dict)
        assert isinstance(artifacts.line_bounds, pa.Table)

    def test_penalty_override_artifacts_are_frozen(self) -> None:
        overrides = _PenaltyOverrideArtifacts(bus_deficit=None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            overrides.bus_deficit = None  # ty: ignore[invalid-assignment] frozen on purpose


class TestCVaRRiskMeasureDiagnostic:
    """``_convert_config_and_stages`` notes the deck's ``AR`` CVaR measure with
    its α and λ, and the stage it starts on when that is not the first."""

    @staticmethod
    def _convert(tmp_path: Path, ar: SimpleNamespace | None) -> list[Diagnostic]:
        dadger = MagicMock()
        dadger.data.of_type.return_value = [] if ar is None else [ar]
        artifacts = DecompCaseArtifacts(
            case=make_decomp_case(tmp_path, calendar=_calendar()),
            id_map=_ID_MAP,
            dadger=dadger,
            calendar=_calendar(),
            vazoes=cast("Vazoes", object()),
            effective=cast("EffectiveCadastro", object()),
            stage_volumes={},
            fan_probabilities=[1.0],
            tx=0.1,
        )
        with (
            patch(
                "novomodelo_bridge.decomp.converters.config.convert_config",
                return_value={},
            ),
            collect() as collected,
        ):
            _convert_config_and_stages(artifacts, MagicMock())
        return collected

    def test_ar_from_the_first_stage_is_noted_with_alpha_and_lambda(
        self, tmp_path: Path
    ) -> None:
        ar = SimpleNamespace(estagio=1, alfa=15.0, lamb=40.0)
        [diagnostic] = self._convert(tmp_path, ar)
        assert diagnostic.code == "decomp-cvar-risk-measure"
        assert diagnostic.severity is Severity.INFO
        assert "CVaR (α 0.15, λ 0.4)" in diagnostic.summary
        assert "on every stage, as DECOMP does" in diagnostic.summary

    def test_ar_from_a_later_stage_names_the_stage_it_starts_on(
        self, tmp_path: Path
    ) -> None:
        ar = SimpleNamespace(estagio=3, alfa=15.0, lamb=40.0)
        [diagnostic] = self._convert(tmp_path, ar)
        assert diagnostic.code == "decomp-cvar-risk-measure"
        assert "CVaR (α 0.15, λ 0.4) from stage 2 (0-based)" in diagnostic.summary

    def test_deck_without_ar_notes_no_risk_measure(self, tmp_path: Path) -> None:
        assert self._convert(tmp_path, None) == []


class TestReleasedRunOfRiverDiagnostic:
    """``_released_runofriver_codes`` lists, by code and name, the run-of-river
    plants above their cascade's first reservoir."""

    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(10, 30, 40))

    @staticmethod
    def _effective(head_regulation: str) -> EffectiveCadastro:
        # 10 -> 30 (reservoir) -> 40 -> sink.
        rows = {
            10: ("HEADWATER   ", head_regulation, 30),
            30: ("RESERVOIR", "M", 40),
            40: ("TAILWATER", "D", 0),
        }
        hidr = pd.DataFrame(
            {
                code: {
                    "nome_usina": name,
                    "tipo_regulacao": regulation,
                    "codigo_usina_jusante": downstream,
                }
                for code, (name, regulation, downstream) in rows.items()
            }
        ).T
        hidr.index.name = "codigo_usina"
        return EffectiveCadastro(base=hidr, n_stages=1, stage_varying={})

    def test_runofriver_above_the_first_reservoir_is_listed(self) -> None:
        with collect() as collected:
            released = _released_runofriver_codes(self._effective("D"), self._ID_MAP)
        assert released == {10}
        [diagnostic] = collected
        assert diagnostic.code == "decomp-runofriver-outflow-relaxed"
        assert diagnostic.severity is Severity.INFO
        assert diagnostic.title.endswith("(1)")
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [[10, "HEADWATER"]]

    def test_cascade_headed_by_a_reservoir_lists_nothing(self) -> None:
        with collect() as collected:
            released = _released_runofriver_codes(self._effective("S"), self._ID_MAP)
        assert released == set()
        assert collected == []


class TestConstraintCensusConflictDiagnostic:
    """``_read_constraint_census`` reports conflicting single-plant flow
    restrictions under the plant's cadastro name."""

    _ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(118,))

    @staticmethod
    def _effective() -> EffectiveCadastro:
        hidr = pd.DataFrame({118: {"nome_usina": "BILLINGS    "}}).T
        hidr.index.name = "codigo_usina"
        return EffectiveCadastro(base=hidr, n_stages=2, stage_varying={})

    def _census(self, dadger: _FakeDadger) -> list[Diagnostic]:
        with collect() as collected:
            _read_constraint_census(
                dadger,
                self._effective(),
                self._ID_MAP,
                frozenset(),
                {},
                gnl_submarkets={},
                ct_submarkets={},
                dadger_path="dadger.rv0",
                dadgnl_path=None,
            )
        return collected

    def test_conflicting_restrictions_are_reported_by_plant_name(self) -> None:
        [diagnostic] = self._census(_qdef_ceiling_and_floor())
        assert diagnostic.code == "decomp-conflicting-flow-restrictions"
        assert diagnostic.severity is Severity.WARNING
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [
            [118, "BILLINGS", "QDEF", "HQ 116, HQ 170", 0, 0, 6.0, 0.0]
        ]

    def test_deck_without_restrictions_reports_no_conflict(self) -> None:
        assert self._census(_FakeDadger()) == []

    def test_a_conflict_on_a_missing_pumping_station_is_not_reported(self) -> None:
        """The restrictions the entity check leaves out are not reported as
        conflicting."""
        diagnostics = self._census(_qdef_ceiling_and_floor(variable="QBOM"))
        assert [d.code for d in diagnostics] == ["decomp-rhq-qbom-no-station"]

    def test_a_gnl_term_is_folded_before_the_entity_check(self) -> None:
        """An FT term on GNL plant 86, which has no CT record, is moved into
        the limits instead of leaving its constraint out, and the stage its
        generation differs by patamar in is listed."""
        dadger = _FakeDadger(
            re=_decl((10, 1, 1)),
            fu=_coeff((10, 118, 1.0, 1)),
            ft=_ft((10, 1, 86, 1.0, 1)),
            lu=_lu((10, 1, None, 900.0, None, 900.0, None, 900.0)),
        )
        with collect() as collected:
            census = _read_constraint_census(
                cast("Dadger", dadger),
                self._effective(),
                self._ID_MAP,
                frozenset(),
                {86: [(100.0, 200.0, 300.0)]},
                gnl_submarkets={86: 1},
                ct_submarkets={},
                dadger_path="dadger.rv0",
                dadgnl_path="dadgnl.rv0",
            )
        [note] = collected
        assert note.code == "decomp-re-gnl-patamar-values"
        assert note.table is not None
        assert note.table.rows == [[10, 86, "0"]]
        [bound] = census.to_bounds
        assert bound.constraint_id == 10
        assert bound.bounds[0].upper == (800.0, 700.0, 600.0)


class TestEmissionCheckWiring:
    """The post-emission self-checks run inside
    ``convert_decomp_case``, before the constraint writes."""

    def test_run_and_gate_raises_on_duplicate_bound_row(self) -> None:
        """tier-1 (no ``example/`` deck): drives the same
        ``emission_checks.run_and_gate`` call ``_convert_decomp_case_impl``
        now makes, over a synthetic in-memory bounds table
        carrying one duplicate ``(hydro_id, stage_id, block_id, column)`` row
        (novomodelo rule 36, ``check_bound_row_uniqueness``) — the gate must raise
        ``EmissionCheckError``, and that exception must still satisfy
        ``isinstance(exc, ValueError)`` for any existing
        ``pytest.raises(ValueError)`` call site."""
        from novomodelo_bridge.core import emission_checks

        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0, 0], type=pa.int32()),
                "stage_id": pa.array([1, 1], type=pa.int32()),
                "block_id": pa.array([None, None], type=pa.int32()),
                "min_outflow_m3s": pa.array([5.0, 5.0], type=pa.float64()),
            }
        )
        bound_families = [
            emission_checks.BoundFamily("Hydro", "hydro_id", hydro_bounds)
        ]

        def _run_emission_checks() -> None:
            emission_checks.check_bound_row_uniqueness(bound_families)

        with pytest.raises(EmissionCheckError) as excinfo:
            emission_checks.run_and_gate(_run_emission_checks)
        assert isinstance(excinfo.value, ValueError)

    def test_decomp_shaped_violation_flips_convert_status_through_the_same_function(
        self,
    ) -> None:
        """A violation built from DECOMP-shaped artifacts still flips the
        verdict via ``cli.app._convert_status`` — the single function both
        pipelines' convert verdicts key off, not a bare inspection of
        the diagnostic."""
        from novomodelo_bridge.cli.verdict import _convert_status
        from novomodelo_bridge.core import diagnostics as dx
        from novomodelo_bridge.core.emission_checks import check_hydro_bounds_no_raising

        hydros = {
            "hydros": [
                {
                    "id": 0,
                    "generation": {
                        "max_turbined_m3s": 100.0,
                        "max_generation_mw": 50.0,
                    },
                    "unit_groups": [
                        {"max_turbined_m3s": 100.0, "max_generation_mw": 50.0}
                    ],
                }
            ]
        }
        hydro_bounds = pa.table(
            {
                "hydro_id": pa.array([0], type=pa.int32()),
                "stage_id": pa.array([1], type=pa.int32()),
                "max_turbined_m3s": pa.array([999.0], type=pa.float64()),
            }
        )

        with dx.collect() as collected:
            check_hydro_bounds_no_raising(hydros, hydro_bounds)

        assert _convert_status(collected, success="ok") == "error"
        assert _convert_status([], success="ok") == "ok"


def _re_generation_record(
    constraint_id: int, *, lower: float | None, upper: float | None
) -> ConstraintRecord:
    """A single-term RE on plant 1's generation, on every block of stage 0."""
    return ConstraintRecord(
        family="RE",
        constraint_id=constraint_id,
        stage_start=0,
        stage_end=0,
        terms=(ConstraintTerm(code=1, coefficient=1.0, variable="generation"),),
        bounds={0: StageBounds(lower=(lower,) * 3, upper=(upper,) * 3)},
        per_block=True,
    )


class TestBoundAccumulatorWiring:
    """The bounds accumulator is the *single* merge point
    for every per-entity bound, and the new pumping family is wired
    end-to-end."""

    def test_pipeline_source_has_no_concat_tables_for_entity_bounds(self) -> None:
        """The naive ``pa.concat_tables`` the old hydro-bounds combine used
        is gone — every ENTITY bound table pipeline.py writes comes from
        ``bounds_accumulator.resolve`` + ``build_bound_tables``.
        The generic emitters' own ``pa.concat_tables(generic_bound_tables)`` call is a
        different, sanctioned merge (folding the RE/RHQ/RHV/RHE
        generic-constraint bound tables into one, mirroring the source
        model's own generic-constraints pipeline) — not a regression of the
        entity-bounds combine this test guards against."""
        import inspect

        from novomodelo_bridge.decomp import pipeline

        source = inspect.getsource(pipeline)
        assert source.count("concat_tables") == 1
        assert "pa.concat_tables(generic_bound_tables)" in source

    def test_over_declared_bound_is_clamped_with_a_note_not_errored(
        self, tmp_path: Path
    ) -> None:
        """An RE ceiling above the plant's declared capacity is capped at it and
        reported as a note naming the RE, so the convert verdict stays "ok"
        instead of erroring on novomodelo rule 43."""
        from novomodelo_bridge.cli.verdict import _convert_status

        diagnostics: list[Diagnostic] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            to_bounds=(_re_generation_record(12, lower=None, upper=1e6),),
            diagnostics_out=diagnostics,
        )

        hydro = json.loads(
            (dst / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"][0]
        capacity = hydro["generation"]["max_generation_mw"]
        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        assert set(table["max_generation_mw"].drop_null().to_pylist()) == {capacity}
        assert "hydro-bounds-raises-declared-capacity" not in {
            d.code for d in diagnostics
        }
        (capped,) = [
            d
            for d in diagnostics
            if d.code == "hydro-bounds-clamped-to-declared-capacity"
        ]
        assert capped.severity is Severity.INFO
        assert capped.table is not None
        assert capped.table.rows == [
            [
                1,
                hydro["name"],
                "Max generation (MW)",
                "RE 12",
                "0",
                1e6,
                round(capacity, 6),
            ]
        ]
        assert _convert_status(diagnostics, success="ok") == "ok"

    def test_hv_storage_ceiling_above_the_reservoir_is_capped_with_a_note(
        self, tmp_path: Path
    ) -> None:
        """A single-term HV ``VARM`` ceiling above the plant's useful volume is
        capped at the reservoir, as DECOMP holds it, and reported as a note
        naming the HV, instead of letting the plant store more than it holds."""
        hv = ConstraintRecord(
            family="HV",
            constraint_id=73,
            stage_start=0,
            stage_end=0,
            terms=(ConstraintTerm(code=1, coefficient=1.0, variable="VARM"),),
            bounds={0: StageBounds(lower=(None,), upper=(1e6,))},
            per_block=False,
        )
        diagnostics: list[Diagnostic] = []
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_bounds=(hv,), diagnostics_out=diagnostics
        )

        hydro = json.loads(
            (dst / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"][0]
        reservoir_max = hydro["reservoir"]["max_storage_hm3"]
        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        assert table["max_storage_hm3"].drop_null().to_pylist() == [reservoir_max]
        (capped,) = [
            d
            for d in diagnostics
            if d.code == "hydro-bounds-clamped-to-declared-capacity"
        ]
        assert capped.table is not None
        ((code, name, limit, set_by, stages, _, cap),) = capped.table.rows
        assert (code, name, limit, set_by, stages) == (
            1,
            hydro["name"],
            "Max storage (hm³)",
            "RHV 73",
            "0",
        )
        assert cap == pytest.approx(reservoir_max)

    def test_re_ceiling_below_the_plant_minimum_stays(self, tmp_path: Path) -> None:
        """A ceiling below the plant's declared minimum is written as the deck
        has it, not raised: the source model violates whichever soft limit is
        cheaper."""
        negated = ConstraintRecord(
            family="RE",
            constraint_id=12,
            stage_start=0,
            stage_end=0,
            terms=(ConstraintTerm(code=1, coefficient=-1.0, variable="generation"),),
            bounds={0: StageBounds(lower=(5.0,) * 3, upper=(None,) * 3)},
            per_block=True,
        )
        diagnostics: list[Diagnostic] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            to_bounds=(negated,),
            diagnostics_out=diagnostics,
        )

        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        assert table["max_generation_mw"].drop_null().to_pylist() == [-5.0] * 3
        assert "hydro-bounds-raised-to-declared-minimum" not in {
            d.code for d in diagnostics
        }

    @pytest.mark.parametrize(
        "floor",
        [
            pytest.param(30.0, id="floor_under_capacity"),
            pytest.param(120.0, id="floor_above_capacity"),
        ],
    )
    def test_generation_floor_above_another_records_ceiling_is_kept(
        self, tmp_path: Path, floor: float
    ) -> None:
        """RE 12's floor above RE 13's ceiling on one plant is written as the
        deck has it, since the source model violates whichever soft limit is
        cheaper, with one warning naming both records and no second report of
        the same cells, even where the floor is also above the capacity."""
        diagnostics: list[Diagnostic] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            to_bounds=(
                _re_generation_record(12, lower=floor, upper=None),
                _re_generation_record(13, lower=None, upper=20.0),
            ),
            diagnostics_out=diagnostics,
        )

        hydro = json.loads(
            (dst / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"][0]
        assert 20.0 < hydro["generation"]["max_generation_mw"] < 120.0
        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        assert table["min_generation_mw"].drop_null().to_pylist() == [floor] * 3
        assert table["max_generation_mw"].drop_null().to_pylist() == [20.0] * 3
        reported = [
            d
            for d in diagnostics
            if d.code
            in {
                "hydro-bounds-raised-to-declared-minimum",
                "hydro-bounds-floor-above-declared-capacity",
                "decomp-bound-floor-above-ceiling",
            }
        ]
        assert [(d.code, d.severity) for d in reported] == [
            ("decomp-bound-floor-above-ceiling", Severity.WARNING)
        ]
        assert reported[0].table is not None
        assert reported[0].table.rows == [
            [1, hydro["name"], "Generation (MW)", "RE 12", "RE 13", "0", floor, 20.0]
        ]

    def test_spillage_floor_above_another_records_ceiling_is_refused(
        self, tmp_path: Path
    ) -> None:
        """novomodelo enforces both spillage limits, so a floor above the
        ceiling has no solution: the conversion stops naming both records."""
        records = tuple(
            ConstraintRecord(
                family="HQ",
                constraint_id=constraint_id,
                stage_start=0,
                stage_end=0,
                terms=(ConstraintTerm(code=1, coefficient=1.0, variable="QVER"),),
                bounds={0: StageBounds(lower=(lower,) * 3, upper=(upper,) * 3)},
                per_block=True,
            )
            for constraint_id, lower, upper in ((30, 70.0, None), (31, None, 60.0))
        )

        with pytest.raises(FieldParseError) as raised:
            _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None, to_bounds=records)

        diagnostic = diagnostic_from_exception(raised.value, context="convert")
        assert diagnostic.code == "source-field-parse"
        assert "spillage of plant 1" in diagnostic.summary
        assert "stage 1, load block 1, a floor of 70.0 m³/s (RHQ 30)" in (
            diagnostic.summary
        )
        assert "ceiling of 60.0 m³/s (RHQ 31)" in diagnostic.summary
        assert raised.value.field == "RHQ 30, RHQ 31"

    @pytest.mark.parametrize(
        ("floor", "settled_floor"), [(100.0 * (1 + 1e-7), 100.0), (101.0, 101.0)]
    )
    def test_storage_floor_above_the_ceiling_is_settled_only_within_precision(
        self, floor: float, settled_floor: float
    ) -> None:
        """A storage floor above the ceiling by less than the deck's written
        precision is lowered to the ceiling silently; past it, the pair stays
        for the shared clamp to refuse, and no warning records it."""
        contribs = [
            BoundContribution(
                family="hydro",
                entity_id=0,
                stage_id=0,
                block_id=None,
                axis="storage",
                lower=low,
                upper=high,
                contributor=contributor,
            )
            for low, high, contributor in (
                (floor, None, "VE"),
                (None, 100.0, "storage-envelope"),
            )
        ]
        kept: list[_KeptConflict] = []
        (row,) = _keep_soft_conflicts(
            resolve(contribs, {0: 1}), lambda _row: (1, "Hydro 1", ""), kept
        )
        assert (row.lower, row.upper) == (settled_floor, 100.0)
        assert kept == []

    @pytest.mark.parametrize(
        ("records", "named"),
        [
            (((30, 50.0, None), (31, None, 20.0)), "RHV 30, RHV 31"),
            (((30, 1e6, None),), "RHV 30"),
        ],
        ids=["above-another-records-ceiling", "above-the-reservoir"],
    )
    def test_hv_storage_floor_above_what_the_stage_allows_is_refused(
        self,
        tmp_path: Path,
        records: tuple[tuple[int, float | None, float | None], ...],
        named: str,
    ) -> None:
        """novomodelo holds a plant's storage at or above the stage floor, so a
        floor above the stage's ceiling or the reservoir has no solution: the
        conversion stops naming the records."""
        hvs = tuple(
            ConstraintRecord(
                family="HV",
                constraint_id=constraint_id,
                stage_start=0,
                stage_end=0,
                terms=(ConstraintTerm(code=1, coefficient=1.0, variable="VARM"),),
                bounds={0: StageBounds(lower=(lower,), upper=(upper,))},
                per_block=False,
            )
            for constraint_id, lower, upper in records
        )

        with pytest.raises(FieldParseError) as raised:
            _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None, to_bounds=hvs)

        diagnostic = diagnostic_from_exception(raised.value, context="convert")
        assert diagnostic.code == "source-field-parse"
        assert "storage" in diagnostic.summary
        assert "stage 1" in diagnostic.summary
        assert raised.value.field == named

    def test_a_qdes_restriction_on_a_plant_without_a_diversion_is_refused(
        self, tmp_path: Path
    ) -> None:
        """The mock deck's plant 1 has no ``desvio`` and no ``AC DESVIO``."""
        qdes = ConstraintRecord(
            family="HQ",
            constraint_id=12,
            stage_start=0,
            stage_end=0,
            terms=(ConstraintTerm(code=1, coefficient=1.0, variable="QDES"),),
            bounds={0: StageBounds(lower=(None,), upper=(50.0,))},
            per_block=True,
        )

        with pytest.raises(FieldParseError) as raised:
            _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None, to_bounds=(qdes,))

        assert "QDES" in str(raised.value)
        assert raised.value.field == "HQ 12"

    def test_no_pumping_records_writes_no_pumping_bounds_file(
        self, tmp_path: Path
    ) -> None:
        """A deck with no QBOM records writes no ``pumping_bounds.parquet``
        at all (the negative half) — the fully-synthetic mock deck
        (``_run_cadastro_pipeline``) carries none."""
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)
        assert not (dst / "constraints" / "pumping_bounds.parquet").exists()


class TestCli:
    def test_convert_decomp_invokes_pipeline(self, tmp_path: Path) -> None:
        runner = CliRunner()
        with patch(
            "novomodelo_bridge.decomp.pipeline.convert_decomp_case"
        ) as mock_convert:
            result = runner.invoke(
                app,
                # --no-fcf: the empty tmp_path is not a discoverable deck, and
                # this test only asserts the pipeline is invoked (convert is
                # mocked), so skip the default boundary-FCF discovery/import.
                [
                    "convert",
                    "decomp",
                    str(tmp_path),
                    str(tmp_path / "out"),
                    "--force",
                    "--no-fcf",
                ],
            )
        assert result.exit_code == 0
        mock_convert.assert_called_once()
        assert mock_convert.call_args.kwargs["force"] is True

    def test_convert_decomp_failure_exits_one(self, tmp_path: Path) -> None:
        runner = CliRunner()
        with patch(
            "novomodelo_bridge.decomp.pipeline.convert_decomp_case",
            side_effect=FileNotFoundError("caso.dat not found"),
        ):
            result = runner.invoke(
                app, ["convert", "decomp", str(tmp_path), str(tmp_path / "out")]
            )
        assert result.exit_code == 1

    def test_convert_decomp_emission_check_error_exits_one(
        self, tmp_path: Path
    ) -> None:
        """A failed self-check exits 1 through the shared failure handler and
        reports its own code under ``--json``."""
        runner = CliRunner()
        with patch(
            "novomodelo_bridge.decomp.pipeline.convert_decomp_case",
            side_effect=EmissionCheckError(
                "The converted case failed 1 self-check (bound-row-duplicate), "
                "so the conversion stopped."
            ),
        ):
            result = runner.invoke(
                app,
                [
                    "convert",
                    "decomp",
                    str(tmp_path),
                    str(tmp_path / "out"),
                    "--json",
                ],
            )
        assert result.exit_code == 1
        verdict = json.loads(result.stdout)
        assert [d["code"] for d in verdict["diagnostics"]] == ["case-self-check-failed"]


# A fully synthetic Tier-1 harness for ``convert_decomp_case`` — no real
# deck under ``example/``. Every converter the pipeline calls other than the
# five wired here (``build_effective_cadastro``, ``convert_initial_storage``,
# ``convert_hydros``, ``convert_hydro_bounds``, ``convert_storage_bounds``)
# is patched to a canned return value, so the test exercises only the
# orchestration: threading the effective cadastro through, combining
# ``hydro_bounds`` with the storage-bounds overlay, and the resolution-report
# summary diagnostic.


def _cadastro_plant_row(
    name: str, sub: int, jusante: int, vmin: float, vmax: float, posto: int = 0
) -> dict:
    return {
        "nome_usina": name,
        "submercado": sub,
        "codigo_usina_jusante": jusante,
        "posto": posto,
        "desvio": 0,
        "volume_minimo": vmin,
        "volume_maximo": vmax,
        "volume_vertedouro": 0.0,
        "volume_desvio": 0.0,
        # emit_rhe_generics computes a per-stage integrated ρ_acum
        # for every operated plant (not only ones an HE record references), so
        # this synthetic fixture needs a regulation type ("M" -- a reservoir --
        # never branches through the run-of-river collapse the rest of this
        # fixture is already validated against) and a reference volume, even
        # though no HE record here ever reads either.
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
        # cota→area coefficients: this reservoir is FPHA-eligible (non-degenerate
        # cota + rho_esp > 0), so convert_hydro_geometry reads these.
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


def _cadastro_hidr_frame() -> pd.DataFrame:
    """Two plants, codes 1 and 2, both on bus (submercado) 1, no cascade."""
    df = pd.DataFrame(
        {
            1: _cadastro_plant_row("PLANT_ONE", 1, 0, 20.0, 100.0, posto=11),
            2: _cadastro_plant_row("PLANT_TWO", 1, 0, 10.0, 50.0, posto=12),
        }
    ).T
    df.index.name = "codigo_usina"
    return df


def _cadastro_uh_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "codigo_usina": 1,
                "volume_inicial": 50.0,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
                "estagio_inicio_producao": None,
                # convert_decomp_case builds hydro_to_ree off this
                "codigo_ree": 1,
            },
            {
                "codigo_usina": 2,
                "volume_inicial": 50.0,
                "vazao_defluente_minima": None,
                "volume_morto_inicial": None,
                "estagio_inicio_producao": None,
                "codigo_ree": 1,
            },
        ]
    )


_CADASTRO_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2))


class _CadastroDadger:
    """Mock ``Dadger`` covering only what the real consumers below need:
    ``.tx.taxa`` (the discount rate), ``.uh(df=True)`` (the operated
    registrations both ``convert_hydros``/``convert_initial_storage`` read),
    and ``.ac(...)`` — returning *ac_volmax_frame* for the ``ACVOLMAX``
    subtype (the real idecomp representation: string month abbreviation,
    float ``semana``/``ano``) and ``None`` (no override) for every other
    ``AC`` subtype, including ``ACVOLMIN`` and the four machine-configuration
    overrides ``convert_hydros`` also probes.
    """

    class _Tx:
        taxa = 12.0

    class _Data:
        """Register API `resolve_cvar` probes: no ``AR`` register (this mock
        deck is risk-neutral), so CVaR resolution yields expectation."""

        @staticmethod
        def of_type(_register: type) -> list[object]:
            return []

    def __init__(
        self,
        ac_volmax_frame: pd.DataFrame | None,
        ac_frames: Mapping[type, pd.DataFrame] | None = None,
    ) -> None:
        self.tx = self._Tx()
        self.data = self._Data()
        self._uh = _cadastro_uh_frame()
        self._ac_volmax_frame = ac_volmax_frame
        self._ac_frames = ac_frames or {}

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

    def vm(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def df_(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ti(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ez(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def fp(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def rt(self, df: bool = False) -> pd.DataFrame | None:
        return None

    def ac(
        self,
        codigo_usina: int | None = None,
        modificacao: type | None = None,
        df: bool = False,
    ) -> pd.DataFrame | None:
        from idecomp.decomp.modelos.dadger import ACVOLMAX

        if modificacao is ACVOLMAX:
            return self._ac_volmax_frame
        return self._ac_frames.get(modificacao) if modificacao else None


def _thermal_entry(code: int, name: str) -> dict:
    return {"id": code, "name": name, "operational_start_date": "2026-07-18"}


def _gnl_entry(code: int, name: str, *, lead_time_hours: float) -> dict:
    return {
        **_thermal_entry(code, name),
        "anticipated_config": {"lead_time_hours": lead_time_hours},
    }


def _run_cadastro_pipeline(
    tmp_path: Path,
    ac_volmax_frame: pd.DataFrame | None,
    *,
    to_generic: tuple[ConstraintRecord, ...] = (),
    to_bounds: tuple[ConstraintRecord, ...] = (),
    rha_detection: object | None = None,
    diagnostics_out: list[Diagnostic] | None = None,
    dry_run: bool = False,
    report_out: list[ConversionReport] | None = None,
    gnl_emission: GnlEmission | None = None,
    convert_gnl_mock_out: list[MagicMock] | None = None,
    turbine_limits: TurbineLimits | None = None,
    gnl_ct_thermals: list[dict] | None = None,
    ac_frames: Mapping[type, pd.DataFrame] | None = None,
    buses_doc: dict | None = None,
    bus_deficit_overrides: pa.Table | None = None,
) -> Path:
    """Run ``convert_decomp_case`` against the fully synthetic mock deck
    above, patching every converter not under test to a canned
    return value. Returns the case directory.

    *to_generic* feeds ``constraint_registers.read_constraints``'s
    ``ConstraintCensus.to_generic`` — every RE/RHQ/RHV/RHE record the
    generic-constraint emitters consume, none of which the mock deck's
    ``Dadger`` can produce for real (it exposes no
    ``RE``/``HQ``/``HV``/``HE``/``CM`` accessors).
    *rha_detection* feeds the
    detection helper the same way — otherwise patched to its
    absent default so this shared fixture keeps regressing the
    bound-combine logic it was built for, undisturbed.

    *diagnostics_out*: ``convert_decomp_case`` now owns its own
    top-level ``dx.collect()``, so a caller-side ``with dx.collect():``
    wrapped around this helper would be shadowed and see nothing. A caller
    that needs the run's diagnostics passes a list here; it is extended in
    place with ``report.diagnostics`` after the (patched) conversion returns.

    *dry_run* threads straight through to ``convert_decomp_case``.
    *report_out*, mirroring *diagnostics_out*'s out-param shape, lets a caller
    inspect the full returned ``ConversionReport`` (e.g. ``would_write_paths``)
    without changing this helper's ``Path``-only return type.

    *gnl_emission* drives the pipeline's GNL wiring
    block (``pipeline.py``'s ``files.dadgnl is not None`` branch), which every
    other caller skips by leaving *gnl_emission* at its ``None`` default. When
    supplied: ``files.dadgnl`` points at a placeholder path so the branch is
    entered; ``Dadger.Dadgnl.read``/``anticipated_conv.read_gnl_model`` are
    patched to a sentinel non-``None`` model (their own decode logic is out of
    scope — the ``test_anticipated`` module owns it);
    ``anticipated_conv.convert_gnl`` is patched to return *gnl_emission*
    verbatim; and ``thermal_conv.convert_thermals`` is swapped from the empty
    default to a single CT thermal (id ``0``), or to *gnl_ct_thermals*.
    *convert_gnl_mock_out*, mirroring *diagnostics_out*'s out-param shape, lets
    a caller recover the ``convert_gnl`` mock (and thus its call args) after
    the patched run — populated only alongside *gnl_emission*.
    *gnl_ct_thermals* replaces that single CT thermal alongside
    *gnl_emission* (``[]`` drives a deck whose only thermals are GNL).

    *turbine_limits* replaces the default flat turbined-flow limits.
    *ac_frames* gives the mock deck the ``AC`` frames of other registers.
    *bus_deficit_overrides* patches the table builder; ``None`` leaves it unpatched.
    """
    from novomodelo_bridge.decomp.files import DecompFiles
    from novomodelo_bridge.decomp.pipeline import convert_decomp_case

    files = DecompFiles(
        revision="rv0",
        dadger=Path("unused/dadger.rv0"),
        vazoes=Path("unused/vazoes.rv0"),
        hidr=Path("unused/hidr.dat"),
        dadgnl=None,
        renovaveis=None,
        polinjus=None,
    )
    dadger = _CadastroDadger(ac_volmax_frame, ac_frames)
    hidr = _cadastro_hidr_frame()
    calendar = _calendar()
    case = make_decomp_case(
        files,
        dadger=dadger,
        hidr=hidr,
        id_map=_CADASTRO_ID_MAP,
        calendar=calendar,
        renovaveis=None,
        # A non-None sentinel enters convert_decomp_case's GNL wiring branch
        # (gated on ``case.dadgnl is not None``); the model's own decode is
        # patched below via ``anticipated_conv.read_gnl_model``, so the
        # sentinel's identity never matters.
        dadgnl=object() if gnl_emission is not None else None,
        polinjus=None,
        libs_restricao_eletrica=None,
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
    # The pre-override baseline hydro_bounds: one RQ/UH-derived min-outflow
    # contribution — the combine logic (one resolve() +
    # build_bound_tables() pass over this plus the real convert_storage_bounds
    # output) is what is under test, not convert_hydro_bounds' own RQ/UH logic
    # (out of scope).
    baseline_hydro_bounds = [
        BoundContribution(
            family="hydro",
            entity_id=1,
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
        "novomodelo_bridge.decomp.pipeline.network_conv.convert_buses": (
            {"buses": []} if buses_doc is None else buses_doc
        ),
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
        # The mock deck carries no inflows, MP/FD registers or tailrace
        # polynomials: the turbined-flow limit's inputs are patched with it.
        "novomodelo_bridge.decomp.pipeline.scenarios_conv.expected_incremental_inflows": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.tailrace_families": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.stage_availability_factors": {},
        "novomodelo_bridge.decomp.pipeline.hydro_conv.compute_turbine_limits": (
            turbine_limits or flat_turbine_limits(_CADASTRO_ID_MAP, len(calendar))
        ),
        "novomodelo_bridge.decomp.pipeline.contracts_conv.read_contracts": [],
        # The mock deck (_CadastroDadger) exposes no
        # RE/HQ/HV/UE accessors, so the special-constraint census and the
        # pumping id map must be patched too — the bound-combine
        # logic is under test, not the special-constraint reader or the
        # pumping id map (both out of scope, exercised elsewhere).
        "novomodelo_bridge.decomp.pipeline.constraint_registers.read_constraints": (
            ConstraintCensus(by_family={}, to_bounds=to_bounds, to_generic=to_generic)
        ),
        "novomodelo_bridge.decomp.pipeline.network_conv.pumping_station_codes": frozenset(),
        "novomodelo_bridge.decomp.pipeline.thermal_conv.ct_submarkets": {},
        # The mock deck has no RHA accessors and no real files
        # (DecompCase.from_directory is patched wholesale above), so the
        # detection helper is patched too, the same way the
        # special-constraint reader above is.
        "novomodelo_bridge.decomp.pipeline"
        ".constraint_registers.detect_unconverted_rha": rha_detection,
    }
    if bus_deficit_overrides is not None:
        patches[
            "novomodelo_bridge.decomp.pipeline"
            ".network_conv.convert_bus_deficit_overrides"
        ] = bus_deficit_overrides
    if gnl_emission is not None:
        # Route the GNL wiring block through
        # its own patches rather than the empty/absent default above —
        # convert_gnl's own decode/placement logic stays out of scope
        # (the ``test_anticipated`` module owns it), only the routing of its
        # *return value* into the written case files is under test here.
        # ``case.dadgnl`` is already the non-None sentinel set above, so only
        # its downstream decode (read_gnl_model) needs patching here.
        gnl_model = object()
        patches["novomodelo_bridge.decomp.pipeline.anticipated_conv.read_gnl_model"] = (
            gnl_model
        )
        patches[
            "novomodelo_bridge.decomp.pipeline.anticipated_conv.fill_undeclared_block_hours"
        ] = gnl_model
        patches[
            "novomodelo_bridge.decomp.pipeline.anticipated_conv.gnl_block_commitments"
        ] = {}
        patches[
            "novomodelo_bridge.decomp.pipeline.anticipated_conv.gnl_submarkets"
        ] = {}
        patches["novomodelo_bridge.decomp.pipeline.anticipated_conv.convert_gnl"] = (
            gnl_emission
        )
        patches["novomodelo_bridge.decomp.pipeline.thermal_conv.convert_thermals"] = {
            "thermals": [_thermal_entry(0, "CT 0")]
            if gnl_ct_thermals is None
            else gnl_ct_thermals
        }
    with ExitStack() as stack:
        entered: dict[str, MagicMock] = {}
        for target, value in patches.items():
            entered[target] = stack.enter_context(patch(target, return_value=value))
        if convert_gnl_mock_out is not None:
            convert_gnl_mock_out.append(
                entered[
                    "novomodelo_bridge.decomp.pipeline.anticipated_conv.convert_gnl"
                ]
            )
        dst = tmp_path / "case"
        report = convert_decomp_case(Path("unused-src"), dst, dry_run=dry_run)
    if diagnostics_out is not None:
        diagnostics_out.extend(report.diagnostics)
    if report_out is not None:
        report_out.append(report)
    return dst


# Two hand-built ``GnlEmission`` fixtures driving
# ``TestGnlWiring`` below via ``_run_cadastro_pipeline``'s ``gnl_emission``
# param — no real ``dadgnl`` deck, no ``convert_gnl`` execution (it is
# mocked). "Populated" carries a non-empty post-study ``thermal_bounds``
# carrier; "empty" mirrors a GS-calendar-only plant (e.g. PSERGIPE I) whose
# post-study stages are all class-4 já-comandada, so none get a
# ``thermal_bounds`` row.
_POPULATED_GNL_EMISSION = GnlEmission(
    thermals=[
        _gnl_entry(1, "GNL A", lead_time_hours=168.0),
        _gnl_entry(2, "GNL B", lead_time_hours=336.0),
    ],
    past_anticipated_commitments=[
        {
            "thermal_id": 1,
            "start_date": "2026-07-18",
            "end_date": "2026-07-25",
            "value_mw": 50.0,
        },
        {
            "thermal_id": 2,
            "start_date": "2026-07-18",
            "end_date": "2026-07-25",
            "value_mw": 30.0,
        },
    ],
    post_study_stages={
        "thermal_stages": [{"start_date": "2026-09-01", "duration_hours": 720.0}],
        "thermal_bounds": [
            {
                "thermal_id": 1,
                "post_study_stage_index": 0,
                "cost_per_mwh": 120.0,
                "min_mw": 0.0,
                "max_mw": 50.0,
            }
        ],
    },
    thermal_codes=frozenset({1, 2}),
)

# What ``convert_gnl`` returns for two ``TG`` plants coded 31 and 32.
_GNL_EMISSION_AFTER_CT_30 = GnlEmission(
    thermals=[
        _gnl_entry(31, "GNL A", lead_time_hours=168.0),
        _gnl_entry(32, "GNL B", lead_time_hours=336.0),
    ],
    past_anticipated_commitments=[
        {
            "thermal_id": 31,
            "start_date": "2026-07-18",
            "end_date": "2026-07-25",
            "value_mw": 50.0,
        },
        {
            "thermal_id": 32,
            "start_date": "2026-07-18",
            "end_date": "2026-07-25",
            "value_mw": 30.0,
        },
    ],
    post_study_stages={
        "thermal_stages": [{"start_date": "2026-09-01", "duration_hours": 720.0}],
        "thermal_bounds": [
            {
                "thermal_id": 31,
                "post_study_stage_index": 0,
                "cost_per_mwh": 120.0,
                "min_mw": 0.0,
                "max_mw": 50.0,
            }
        ],
    },
    thermal_codes=frozenset({31, 32}),
)

_EMPTY_THERMAL_BOUNDS_GNL_EMISSION = GnlEmission(
    thermals=[
        _gnl_entry(1, "GNL A", lead_time_hours=168.0),
    ],
    past_anticipated_commitments=[
        {
            "thermal_id": 1,
            "start_date": "2026-07-18",
            "end_date": "2026-07-25",
            "value_mw": 20.0,
        }
    ],
    post_study_stages={
        "thermal_stages": [{"start_date": "2026-09-01", "duration_hours": 720.0}],
        "thermal_bounds": [],
    },
    thermal_codes=frozenset({1}),
)


class TestGnlWiring:
    """The pipeline's GNL block, driven through ``_run_cadastro_pipeline``'s
    ``gnl_emission`` param with ``convert_gnl`` mocked (no real ``dadgnl``
    deck): the pipeline passes ``convert_gnl`` its inputs and writes the
    ``GnlEmission`` it returns — thermals, past commitments and the GS-driven
    post-study calendar — to disk."""

    def test_gnl_conversion_receives_the_ct_codes(self, tmp_path: Path) -> None:
        """``ct_codes`` are the run's ``CT`` codes, and ``thermals.json`` lists
        the ``CT`` and GNL thermals together in ascending id; ``bus_id_of`` is the run's own ``id_map.bus_id``;
        ``calendar`` is the operative calendar ``stages.json`` is written from."""
        convert_gnl_mock_out: list[MagicMock] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            gnl_emission=_GNL_EMISSION_AFTER_CT_30,
            convert_gnl_mock_out=convert_gnl_mock_out,
            gnl_ct_thermals=[_thermal_entry(30, "CT 30"), _thermal_entry(7, "CT 7")],
        )

        [convert_gnl_mock] = convert_gnl_mock_out
        convert_gnl_mock.assert_called_once()
        call_kwargs = convert_gnl_mock.call_args.kwargs
        assert call_kwargs["ct_codes"] == _CADASTRO_ID_MAP.thermal_codes
        assert call_kwargs["bus_id_of"] == _CADASTRO_ID_MAP.bus_id
        thermals = json.loads(
            (dst / "system" / "thermals.json").read_text(encoding="utf-8")
        )["thermals"]
        assert [(t["id"], t["name"]) for t in thermals] == [
            (7, "CT 7"),
            (30, "CT 30"),
            (31, "GNL A"),
            (32, "GNL B"),
        ]
        written_stages = json.loads((dst / "stages.json").read_text(encoding="utf-8"))[
            "stages"
        ]
        assert [
            (s.start_date.isoformat(), s.end_date.isoformat())
            for s in call_kwargs["calendar"]
        ] == [(s["start_date"], s["end_date"]) for s in written_stages]

    def test_populated_emission_routes_thermals_and_past_boundary(
        self, tmp_path: Path
    ) -> None:
        """Every created GNL thermal id lands in ``thermals.json``, sorted
        ascending; the past boundary lands in ``boundary_conditions.json`` as
        each thermal's ``commitments``, with no ``future_anticipated_deliveries``
        key (retired); the post-study bounds land on the thermal that has
        them and the calendar in ``stages.json``, ids continuing the study's."""
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, gnl_emission=_POPULATED_GNL_EMISSION
        )

        thermal_ids = [
            t["id"]
            for t in json.loads(
                (dst / "system" / "thermals.json").read_text(encoding="utf-8")
            )["thermals"]
        ]
        assert thermal_ids == sorted(thermal_ids)
        assert {1, 2}.issubset(set(thermal_ids))

        boundary = json.loads(
            (dst / "boundary_conditions.json").read_text(encoding="utf-8")
        )
        by_thermal = {t["thermal_id"]: t for t in boundary["thermals"]}
        assert by_thermal[1]["commitments"] == [
            {"start_date": "2026-07-18", "end_date": "2026-07-25", "value_mw": 50.0}
        ]
        assert by_thermal[2]["commitments"] == [
            {"start_date": "2026-07-18", "end_date": "2026-07-25", "value_mw": 30.0}
        ]
        assert by_thermal[1]["post_study_bounds"] == [
            {"stage_id": 3, "cost_per_mwh": 120.0, "min_mw": 0.0, "max_mw": 50.0}
        ]
        assert "post_study_bounds" not in by_thermal[2]
        assert "future_anticipated_deliveries" not in boundary

        stages = json.loads((dst / "stages.json").read_text(encoding="utf-8"))
        assert stages["post_study_thermal_stages"] == [
            {"id": 3, "start_date": "2026-09-01", "end_date": "2026-10-01"}
        ]
        assert not (dst / "initial_conditions.json").exists()
        assert not (dst / "post_study_stages.json").exists()

    def test_gnl_thermal_takes_its_registered_start_date(self, tmp_path: Path) -> None:
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            gnl_emission=GnlEmission(
                thermals=[_gnl_entry(86, "ST.CRUZ NOVA", lead_time_hours=168.0)],
                past_anticipated_commitments=[],
                post_study_stages=None,
                thermal_codes=frozenset({86}),
            ),
        )

        thermals = json.loads(
            (dst / "system" / "thermals.json").read_text(encoding="utf-8")
        )["thermals"]
        start_dates = {t["name"]: t["operational_start_date"] for t in thermals}
        assert start_dates["ST.CRUZ NOVA"] == "1967-07-01"

    def test_empty_thermal_bounds_still_writes_post_study_thermal_stages(
        self, tmp_path: Path
    ) -> None:
        """A GS-calendar-only plant whose post-study stages are all class-4
        (empty ``post_study_stages["thermal_bounds"]``) still gets
        ``post_study_thermal_stages`` in ``stages.json`` (non-``None``
        calendar) but no ``post_study_bounds``; ``boundary_conditions.json``
        carries no ``future_anticipated_deliveries`` key (retired)."""
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            gnl_emission=_EMPTY_THERMAL_BOUNDS_GNL_EMISSION,
        )

        stages = json.loads((dst / "stages.json").read_text(encoding="utf-8"))
        assert stages["post_study_thermal_stages"] == [
            {"id": 3, "start_date": "2026-09-01", "end_date": "2026-10-01"}
        ]

        boundary = json.loads(
            (dst / "boundary_conditions.json").read_text(encoding="utf-8")
        )
        assert all("post_study_bounds" not in t for t in boundary["thermals"])
        assert "future_anticipated_deliveries" not in boundary

    def test_summary_log_names_only_thermal_count(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The summary log names only the emitted GNL thermal count -- no
        "future anticipated deliver(y/ies)" or "post-horizon deliver(y/ies)"
        clause."""
        with caplog.at_level(logging.INFO, logger="novomodelo_bridge.decomp.pipeline"):
            _run_cadastro_pipeline(
                tmp_path, ac_volmax_frame=None, gnl_emission=_POPULATED_GNL_EMISSION
            )

        thermal_matches = [
            r
            for r in caplog.records
            if "GNL anticipated thermals emitted from dadgnl: 2" in r.message
        ]
        assert len(thermal_matches) == 1
        assert not any(
            "future anticipated deliver" in r.message for r in caplog.records
        )
        assert not any("post-horizon deliver" in r.message for r in caplog.records)


def _valid_deficit_table() -> pa.Table:
    depths = tuple(tuple((100.0, None) for _ in range(3)) for _ in range(3))
    table = bus_deficit_override_table(
        [BusDeficitCurve(0, (500.0, 5000.0), depths)], [3, 3, 3]
    )
    assert table is not None
    return table


def _two_segment_buses() -> dict:
    return {
        "buses": [
            {
                "id": 0,
                "deficit_segments": [
                    {"depth_mw": 100.0, "cost": 500.0},
                    {"depth_mw": None, "cost": 5000.0},
                ],
            }
        ]
    }


class TestBusDeficitOverrides:
    def test_conversion_builds_the_table_from_curves_loads_id_map_and_calendar(
        self, tmp_path: Path
    ) -> None:
        with patch(
            "novomodelo_bridge.decomp.pipeline.network_conv"
            ".convert_bus_deficit_overrides",
            return_value=None,
        ) as build:
            _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)

        build.assert_called_once_with(
            DecompDeficitCurves(subsystems=(), max_cost=0.0),
            {},
            _CADASTRO_ID_MAP,
            _calendar(),
        )

    @pytest.mark.parametrize(
        ("break_table", "code"),
        [
            pytest.param(
                lambda table: pa.concat_tables([table, table.slice(0, 1)]),
                "bound-row-duplicate",
                id="duplicate-key",
            ),
            pytest.param(
                lambda table: pa.concat_tables(
                    [
                        table,
                        table.slice(0, 2).set_column(
                            table.column_names.index("block_id"),
                            "block_id",
                            pa.array([3, 3], type=pa.int32()),
                        ),
                    ]
                ),
                "bound-block-id-out-of-range",
                id="block-out-of-range",
            ),
            pytest.param(
                lambda table: table.slice(1),
                "bus-deficit-curve-incomplete",
                id="incomplete-curve",
            ),
            pytest.param(
                lambda table: table.set_column(
                    table.column_names.index("depth_mw"),
                    "depth_mw",
                    pa.array(
                        [-1.0, *table["depth_mw"].to_pylist()[1:]], type=pa.float64()
                    ),
                ),
                "bus-deficit-curve-invalid",
                id="invalid-curve",
            ),
        ],
    )
    def test_a_defective_table_stops_the_conversion_before_writing(
        self,
        tmp_path: Path,
        break_table: Callable[[pa.Table], pa.Table],
        code: str,
    ) -> None:
        with pytest.raises(EmissionCheckError, match=rf"\({code}\)"):
            _run_cadastro_pipeline(
                tmp_path,
                ac_volmax_frame=None,
                buses_doc=_two_segment_buses(),
                bus_deficit_overrides=break_table(_valid_deficit_table()),
            )

        case = tmp_path / "case"
        assert not (case / "system" / "buses.json").exists()
        assert not (case / "constraints").exists()

    def test_a_valid_table_is_written_as_built(self, tmp_path: Path) -> None:
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            buses_doc=_two_segment_buses(),
            bus_deficit_overrides=_valid_deficit_table(),
        )

        written = pq.read_table(
            dst / "constraints" / "penalty_overrides_bus_deficit.parquet"
        )
        assert written.equals(_valid_deficit_table())

    def test_no_table_writes_no_file(self, tmp_path: Path) -> None:
        report_out: list[ConversionReport] = []
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, report_out=report_out
        )

        target = dst / "constraints" / "penalty_overrides_bus_deficit.parquet"
        [report] = report_out
        assert not target.exists()
        assert str(target) not in report.would_write_paths

    def test_dry_run_lists_the_override_file_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        report_out: list[ConversionReport] = []
        with patch(
            "novomodelo_bridge.novomodelo.case_writer.pq.write_table"
        ) as write_table:
            dst = _run_cadastro_pipeline(
                tmp_path,
                ac_volmax_frame=None,
                buses_doc=_two_segment_buses(),
                bus_deficit_overrides=_valid_deficit_table(),
                dry_run=True,
                report_out=report_out,
            )

        [report] = report_out
        assert (
            str(dst / "constraints" / "penalty_overrides_bus_deficit.parquet")
            in report.would_write_paths
        )
        assert write_table.call_count == 0


class TestOptionalLinesAndThermals:
    def test_no_lines_and_no_thermals_omits_both_files(self, tmp_path: Path) -> None:
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)

        assert (dst / "system" / "buses.json").is_file()
        assert not (dst / "system" / "lines.json").exists()
        assert not (dst / "system" / "thermals.json").exists()

    def test_dry_run_does_not_list_the_omitted_files(self, tmp_path: Path) -> None:
        report_out: list[ConversionReport] = []
        _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, dry_run=True, report_out=report_out
        )

        [report] = report_out
        names = {Path(p).as_posix() for p in report.would_write_paths}
        assert any(n.endswith("system/buses.json") for n in names)
        assert not any(n.endswith("system/lines.json") for n in names)
        assert not any(n.endswith("system/thermals.json") for n in names)

    def test_gnl_only_deck_passes_the_id_map_ct_codes(self, tmp_path: Path) -> None:
        convert_gnl_mock_out: list[MagicMock] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            gnl_emission=_EMPTY_THERMAL_BOUNDS_GNL_EMISSION,
            convert_gnl_mock_out=convert_gnl_mock_out,
            gnl_ct_thermals=[],
        )

        [convert_gnl_mock] = convert_gnl_mock_out
        assert (
            convert_gnl_mock.call_args.kwargs["ct_codes"]
            == _CADASTRO_ID_MAP.thermal_codes
        )
        thermals = json.loads(
            (dst / "system" / "thermals.json").read_text(encoding="utf-8")
        )
        assert thermals["thermals"] == _EMPTY_THERMAL_BOUNDS_GNL_EMISSION.thermals


class TestCadastroPipelineWiring:
    """``build_effective_cadastro`` threads into
    ``convert_decomp_case`` and the storage-bounds overlay folds into the
    same ``hydro_bounds.parquet`` the RQ/UH minimum-outflow rows populate."""

    def test_no_override_regresses_hydro_bounds_and_entity_output(
        self, tmp_path: Path
    ) -> None:
        """No ``AC`` volume record: the combined table equals the pre-override
        baseline (no storage rows), and ``boundary_conditions.json`` /
        ``system/hydros.json`` reflect the base registry values unchanged."""
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)

        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        assert table.num_rows == 1
        assert table["min_outflow_m3s"].to_pylist() == [5.0]
        assert table["min_storage_hm3"].to_pylist() == [None]
        assert table["max_storage_hm3"].to_pylist() == [None]

        hydros = json.loads(
            (dst / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"]
        reservoirs = {h["id"]: h["reservoir"] for h in hydros}
        assert reservoirs[1] == {"min_storage_hm3": 20.0, "max_storage_hm3": 100.0}
        assert reservoirs[2] == {"min_storage_hm3": 10.0, "max_storage_hm3": 50.0}

        hydros_boundary = json.loads(
            (dst / "boundary_conditions.json").read_text(encoding="utf-8")
        )["hydros"]
        values = {row["hydro_id"]: row["storage_hm3"] for row in hydros_boundary}
        # 50% of the base [20, 100] / [10, 50] ranges.
        assert values[1] == pytest.approx(60.0)
        assert values[2] == pytest.approx(30.0)

    def test_plant_turbine_limit_lands_in_hydro_bounds(self, tmp_path: Path) -> None:
        """A plant-wide turbined-flow limit is that plant's ``max_turbined_m3s``
        on every stage, including the stages where it equals its groups' sum."""
        limits = TurbineLimits(
            {(1, 0): (100.0,) * 3, (2, 0): (100.0,) * 3},
            plant_caps={1: (100.0, 80.0, 100.0)},
            fit_maxima={1: (100.0, 80.0, 100.0), 2: (100.0,) * 3},
        )
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, turbine_limits=limits
        )

        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        rows = [
            (row["hydro_id"], row["stage_id"], row["max_turbined_m3s"])
            for row in table.to_pylist()
            if row["max_turbined_m3s"] is not None
        ]
        assert rows == [(1, 0, 100.0), (1, 1, 80.0), (1, 2, 100.0)]

    def test_boundary_conditions_json_stamps_schema_as_first_key(
        self, tmp_path: Path
    ) -> None:
        """``$schema`` is the first key of DECOMP ``boundary_conditions.json``,
        pinned to the registry."""
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)

        doc = json.loads((dst / "boundary_conditions.json").read_text(encoding="utf-8"))
        assert next(iter(doc)) == "$schema"
        assert doc["$schema"] == novomodelo_schemas.schema_url_for(
            "boundary_conditions.json"
        )

    def test_temporal_override_adds_storage_rows_and_raises_the_entity_envelope(
        self, tmp_path: Path
    ) -> None:
        """An ``ACVOLMAX`` row raising plant 1's ``volume_maximo`` to 250.0
        from the final stage forward widens its entity envelope to 250.0
        (``system/hydros.json``) and adds override rows to the combined
        ``hydro_bounds`` table. Per Rule A (``storage_envelope``):
        the raised (final) stage itself now *equals* the widened envelope and
        needs no override row; the earlier stages, which still sit at the
        narrower pre-raise ceiling, are what differ from it and get the
        override rows — non-null ``max_storage_hm3``, null ``min_outflow_m3s``.
        """
        ac_volmax_frame = pd.DataFrame(
            [
                {
                    "codigo_usina": 1,
                    "volume": 250.0,
                    "mes": "AGO",
                    "semana": 0.0,
                    "ano": 2026.0,
                }
            ]
        )
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=ac_volmax_frame)

        table = pq.read_table(dst / "constraints" / "hydro_bounds.parquet")
        storage_rows = table.to_pylist()
        storage_only = [
            row
            for row in storage_rows
            if row["max_storage_hm3"] is not None and row["min_outflow_m3s"] is None
        ]
        assert len(storage_only) >= 1
        assert all(row["max_storage_hm3"] == 100.0 for row in storage_only)
        # The pre-override baseline row (min_outflow, no storage columns)
        # is still present, untouched by the combine.
        outflow_only = [row for row in storage_rows if row["min_outflow_m3s"] == 5.0]
        assert len(outflow_only) == 1

        hydros = json.loads(
            (dst / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"]
        reservoirs = {h["id"]: h["reservoir"] for h in hydros}
        assert reservoirs[1]["max_storage_hm3"] == pytest.approx(250.0)

    def test_temporal_override_emits_exactly_one_summary_diagnostic(
        self, tmp_path: Path
    ) -> None:
        """The resolution-report summary is a single INFO diagnostic naming
        ``volume_maximo`` among the applied overrides.

        ``convert_decomp_case`` now owns its own top-level
        ``dx.collect()``, so this reads the diagnostics via
        ``_run_cadastro_pipeline``'s ``diagnostics_out`` rather than an outer
        ``dx.collect()`` (which would be shadowed and see nothing)."""
        from novomodelo_bridge.core import diagnostics as dx

        ac_volmax_frame = pd.DataFrame(
            [
                {
                    "codigo_usina": 1,
                    "volume": 250.0,
                    "mes": "AGO",
                    "semana": 0.0,
                    "ano": 2026.0,
                }
            ]
        )
        collected: list[dx.Diagnostic] = []
        _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=ac_volmax_frame, diagnostics_out=collected
        )

        cadastro_diagnostics = [
            d for d in collected if d.code == "cadastro-overrides-applied"
        ]
        assert len(cadastro_diagnostics) == 1
        assert cadastro_diagnostics[0].severity is dx.Severity.INFO
        assert cadastro_diagnostics[0].table is not None
        assert cadastro_diagnostics[0].table.rows == [["VOLMAX", 1]]

    def test_only_overrides_after_the_horizon_are_reported_as_changing_nothing(
        self,
    ) -> None:
        diagnostic = _cadastro_overrides_diagnostic(
            CadastroResolutionReport(
                applied={},
                out_of_horizon=(
                    OutOfHorizon(code=1, param="volume_maximo", mes=12, ano=2026),
                ),
            )
        )

        assert diagnostic.code == "cadastro-overrides-applied"
        assert diagnostic.severity is Severity.INFO
        assert diagnostic.title.endswith(" (1)")
        assert "(0)" not in diagnostic.title
        assert "below" not in diagnostic.summary
        assert diagnostic.table is None

    def test_an_unconverted_ac_register_warns_as_check_decomp_does(
        self, tmp_path: Path
    ) -> None:
        """``convert decomp`` raises the ``AC`` WARNING ``check decomp`` raises
        for a register it does not read, from the same builder."""
        from idecomp.decomp.modelos.dadger import ACCOTVAZ

        ac_frames: dict[type, pd.DataFrame] = {
            ACCOTVAZ: pd.DataFrame([{"codigo_usina": 1}])
        }
        collected: list[Diagnostic] = []
        _run_cadastro_pipeline(
            tmp_path, None, ac_frames=ac_frames, diagnostics_out=collected
        )

        [deferred] = [d for d in collected if d.code == "decomp-ac-overrides-deferred"]
        assert deferred == ac_overrides_deferred_diagnostic(
            _CadastroDadger(None, ac_frames)
        )
        assert deferred.table is not None
        assert deferred.table.rows == [["COTVAZ"]]


# Synthetic RE/RHQ/RHV/RHE ``to_generic`` records for
# ``TestGenericConstraintWiring`` below. Every record uses plant codes 1/2 —
# the shared ``_cadastro_hidr_frame``/``_cadastro_uh_frame`` fixture's two
# plants, both members of REE 1 (``_cadastro_uh_frame``'s ``codigo_ree``) —
# and is deliberately multi-term (RE/HQ/HV) or the whole-REE energy sum (HE),
# so none of the four ever lowers to an entity bound (``lowers_to_bound``);
# every one lands in ``census.to_generic``, the generic-constraint territory.
_N_BLOCKS = 3  # matches _calendar()'s 3-block stages


def _synthetic_re_record() -> ConstraintRecord:
    """Two-hydro-generation RE record, upper-bounded only."""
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


def _synthetic_rhq_record() -> ConstraintRecord:
    """Two-term HQ flow-mix record, bounded on both sides."""
    return ConstraintRecord(
        family="HQ",
        constraint_id=902,
        stage_start=0,
        stage_end=2,
        terms=(
            ConstraintTerm(code=1, coefficient=1.0, variable="QDEF"),
            ConstraintTerm(code=2, coefficient=-1.0, variable="QDEF"),
        ),
        bounds={
            stage: StageBounds(lower=(-50.0,) * _N_BLOCKS, upper=(50.0,) * _N_BLOCKS)
            for stage in range(3)
        },
        per_block=True,
    )


def _synthetic_rhv_record() -> ConstraintRecord:
    """Two-``VARM`` (multi-plant stored-volume) HV record, lower-bounded only."""
    return ConstraintRecord(
        family="HV",
        constraint_id=903,
        stage_start=0,
        stage_end=2,
        terms=(
            ConstraintTerm(code=1, coefficient=1.0, variable="VARM"),
            ConstraintTerm(code=2, coefficient=1.0, variable="VARM"),
        ),
        bounds={stage: StageBounds(lower=(5.0,), upper=(None,)) for stage in range(3)},
        per_block=False,
    )


#: The RHE record's percentage limit — deliberately a *percentage*
#: (``tipo_limite=2``) rather than an absolute MWmes limit, so its RHS
#: genuinely references the maximum-energy and fraction sigils (an absolute
#: limit would not exercise the RHS wiring at all).
_RHE_LIMITE_PCT = 40.0


def _synthetic_rhe_record() -> ConstraintRecord:
    """One-REE HE record, a percentage-of-EARM limit pulling in both plants
    of REE 1 — both monthly-regulating (``tipo_regulacao="M"``) reservoirs
    per :func:`_cadastro_plant_row`, so both are participating reservoirs."""
    return ConstraintRecord(
        family="HE",
        constraint_id=904,
        stage_start=0,
        stage_end=2,
        terms=(ConstraintTerm(code=1, coefficient=1.0, variable="energy"),),
        bounds={
            stage: StageBounds(lower=(_RHE_LIMITE_PCT,), upper=(None,))
            for stage in range(3)
        },
        per_block=False,
        tipo_limite=2,
        he_meta=HeMeta(valor_penalidade=500.0),
    )


def _all_synthetic_generics() -> tuple[ConstraintRecord, ...]:
    """RE, then the combined RHQ/RHV family, then RHE — the fixed emission
    order, in one census, for the cross-emitter id-allocation tests."""
    return (
        _synthetic_re_record(),
        _synthetic_rhq_record(),
        _synthetic_rhv_record(),
        _synthetic_rhe_record(),
    )


class TestGenericConstraintWiring:
    """The generic-constraint emitters wired
    into ``convert_decomp_case`` over one shared 0-based id allocator.
    Tier-1 synthetic only — the ``_run_cadastro_pipeline`` mock deck,
    extended with a ``to_generic`` census; no real deck, no ``import novomodelo``.
    """

    def test_ids_are_dense_and_unique_across_the_emitters(self, tmp_path: Path) -> None:
        """RE (one upper-only id) -> the combined RHQ/RHV emitter (one
        genuinely two-sided HQ id under novomodelo's sense-free interval model + one
        lower-only HV id) -> RHE (one id over its three stages) share a
        single running allocator, so the 4 emitted ids form a gap-free
        ``range(4)`` with no collision, regardless of which emitter produced
        which id."""
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=_all_synthetic_generics()
        )
        doc = json.loads(
            (dst / "constraints" / "generic_constraints.json").read_text(
                encoding="utf-8"
            )
        )
        ids = [c["id"] for c in doc["constraints"]]
        assert len(ids) == 4
        assert sorted(ids) == list(range(len(ids)))
        assert len(ids) == len(set(ids))
        # Fixed emission order: RE, then HQ/HV (combined), then RHE. The
        # genuinely two-sided HQ record is one interval constraint, not two.
        by_family = [c["name"].split("_")[0] for c in doc["constraints"]]
        assert by_family == ["RE", "HQ", "HV", "RHE"]

    def test_writes_both_generic_files_when_generics_present(
        self, tmp_path: Path
    ) -> None:
        """Positive half: a deck with >= 1 surviving generic writes
        both ``generic_constraints.json`` and
        ``generic_constraint_bounds.parquet``."""
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=_all_synthetic_generics()
        )
        assert (dst / "constraints" / "generic_constraints.json").is_file()
        assert (dst / "constraints" / "generic_constraint_bounds.parquet").is_file()

    def test_writes_neither_generic_file_when_none_survive(
        self, tmp_path: Path
    ) -> None:
        """Negative half: the baseline mock deck (no ``to_generic``
        records at all) writes neither file."""
        dst = _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)
        assert not (dst / "constraints" / "generic_constraints.json").exists()
        assert not (dst / "constraints" / "generic_constraint_bounds.parquet").exists()

    def test_an_hq_constraint_on_a_plant_not_operated_is_left_out(
        self, tmp_path: Path
    ) -> None:
        base = _synthetic_rhq_record()
        on_unoperated = dataclasses.replace(
            base,
            terms=(
                base.terms[0],
                ConstraintTerm(code=3, coefficient=1.0, variable="QDEF"),
            ),
        )
        found: list[Diagnostic] = []

        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            to_generic=(on_unoperated,),
            diagnostics_out=found,
        )

        [left_out] = [d for d in found if d.code == "decomp-rhq-plant-not-operated"]
        assert left_out.table is not None
        assert left_out.table.rows == [[902, 3]]
        assert not (dst / "constraints" / "generic_constraints.json").exists()

    def test_stage_varying_coefficient_is_declared_without_rhe(
        self, tmp_path: Path
    ) -> None:
        """A per-stage coefficient alone, with no RHE constraint, still writes
        ``generic_parameters.json`` declaring the parameter it reads."""
        base = _synthetic_rhv_record()
        varying = dataclasses.replace(
            base,
            terms=(
                base.terms[0],
                dataclasses.replace(base.terms[1], schedule=((0, 1.0), (2, 2.0))),
            ),
        )
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=(varying,)
        )

        doc = json.loads(
            (dst / "constraints" / "generic_constraints.json").read_text(
                encoding="utf-8"
            )
        )
        assert "@coef_hv903_t1" in doc["constraints"][0]["expression"]
        params = {
            p["name"]: p
            for p in json.loads(
                (dst / "constraints" / "generic_parameters.json").read_text(
                    encoding="utf-8"
                )
            )["scalar_parameters"]
        }
        values = dict(params["coef_hv903_t1"]["values"])
        assert params["coef_hv903_t1"]["kind"] == "per_stage"
        assert [values[s] for s in range(3)] == [1.0, 1.0, 2.0]

    def test_no_parameters_file_when_no_expression_reads_one(
        self, tmp_path: Path
    ) -> None:
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=(_synthetic_rhv_record(),)
        )
        assert (dst / "constraints" / "generic_constraints.json").is_file()
        assert not (dst / "constraints" / "generic_parameters.json").exists()

    def test_rhe_sigils_are_declared_and_drive_the_rhs(self, tmp_path: Path) -> None:
        """Every ``@name`` an RHE expression references is declared in
        ``generic_parameters.json``: the stored-energy terms as novomodelo's
        computed MWh parameters, and the percentage limit as a per-stage
        ``limite/100`` fraction — proving the pipeline wires the
        scalar-parameters half and the RHE emitter half together."""
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=(_synthetic_rhe_record(),)
        )

        doc = json.loads(
            (dst / "constraints" / "generic_constraints.json").read_text(
                encoding="utf-8"
            )
        )
        rhe = doc["constraints"]
        assert [c["name"] for c in rhe] == ["RHE_904"]

        params = {
            p["name"]: p
            for p in json.loads(
                (dst / "constraints" / "generic_parameters.json").read_text(
                    encoding="utf-8"
                )
            )["scalar_parameters"]
        }
        referenced = set(re.findall(r"@(\w+)", rhe[0]["expression"]))
        assert referenced == {
            "rho_acum_mwh_h1",
            "rho_acum_mwh_h2",
            "earm_max_mwh_h1",
            "earm_max_mwh_h2",
            "pct_rhe904",
        }
        assert {
            name: params[name]["computed_spec"]["tag"]
            for name in referenced
            if name != "pct_rhe904"
        } == {
            "rho_acum_mwh_h1": "integrated_accumulated_productivity_mwh_per_hm3",
            "rho_acum_mwh_h2": "integrated_accumulated_productivity_mwh_per_hm3",
            "earm_max_mwh_h1": "max_stored_energy_mwh",
            "earm_max_mwh_h2": "max_stored_energy_mwh",
        }
        assert params["pct_rhe904"]["kind"] == "per_stage"
        assert [v for _, v in params["pct_rhe904"]["values"]] == pytest.approx(
            [_RHE_LIMITE_PCT / 100.0] * 3
        )

        # Fixture plants (codes 1, 2 -> hids 1, 2) share no coupled cascade.
        assert rhe[0]["expression"].endswith(
            " >= @pct_rhe904 * (@earm_max_mwh_h1 + @earm_max_mwh_h2)"
        )

        bounds = pq.read_table(
            dst / "constraints" / "generic_constraint_bounds.parquet"
        ).to_pylist()
        rows = [row for row in bounds if row["constraint_id"] == rhe[0]["id"]]
        assert [(r["stage_id"], r["bound_lower"], r["bound_upper"]) for r in rows] == [
            (s, 0.0, None) for s in range(3)
        ]

    def test_detection_diagnostics_flow_through_the_dx_sink(
        self, tmp_path: Path
    ) -> None:
        """The RHA detection diagnostic is
        captured on the returned ``ConversionReport``, not only logged.

        ``convert_decomp_case`` now owns its own top-level
        ``dx.collect()``, so this reads the diagnostics via
        ``_run_cadastro_pipeline``'s ``diagnostics_out`` rather than an outer
        ``dx.collect()`` (which would be shadowed and see nothing)."""
        from novomodelo_bridge.core import diagnostics as dx

        rha_diagnostic = dx.Diagnostic(
            code="decomp-rha-family-unconverted",
            severity=dx.Severity.WARNING,
            category="Special constraints",
            title="RHA family not converted",
            summary="synthetic RHA finding",
        )

        collected: list[dx.Diagnostic] = []
        _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            rha_detection=rha_diagnostic,
            diagnostics_out=collected,
        )

        assert "decomp-rha-family-unconverted" in {d.code for d in collected}

    def test_generic_bounds_are_zstd_and_envelope_matches_the_shared_writer(
        self, tmp_path: Path
    ) -> None:
        """``generic_constraint_bounds.parquet`` compresses with zstd
        (novomodelo C3: snappy unsupported), and ``generic_constraints.json``'s
        envelope key + ``$schema`` match the registry entry the source
        model's own generic-constraints writer (``converters/constraints.py``)
        also reads, confirmed by loading both."""
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, to_generic=_all_synthetic_generics()
        )

        bounds_path = dst / "constraints" / "generic_constraint_bounds.parquet"
        metadata = pq.ParquetFile(bounds_path).metadata
        for row_group_index in range(metadata.num_row_groups):
            row_group = metadata.row_group(row_group_index)
            for column_index in range(row_group.num_columns):
                assert row_group.column(column_index).compression == "ZSTD"

        doc = json.loads(
            (dst / "constraints" / "generic_constraints.json").read_text(
                encoding="utf-8"
            )
        )
        assert doc["$schema"] == novomodelo_schemas.schema_url_for(
            "constraints/generic_constraints.json"
        )
        assert set(doc) == {"$schema", "constraints"}


class TestDryRun:
    """``dry_run`` threads through both DECOMP write
    seams (the in-impl ``_write_json``/``_write_parquet`` closures and the
    ``write_scalar_parameters`` seam) and the partial-write cleanup arm."""

    def test_dry_run_writes_nothing_and_records_would_write_paths(
        self, tmp_path: Path
    ) -> None:
        report_out: list[ConversionReport] = []
        dst = _run_cadastro_pipeline(
            tmp_path, ac_volmax_frame=None, dry_run=True, report_out=report_out
        )

        assert not dst.exists()
        [report] = report_out
        assert str(dst / "config.json") in report.would_write_paths
        assert str(dst / "stages.json") in report.would_write_paths
        assert str(dst / "boundary_conditions.json") in report.would_write_paths
        assert str(dst / "initial_conditions.json") not in report.would_write_paths

    def test_dry_run_defers_generic_parameters_but_records_its_path(
        self, tmp_path: Path
    ) -> None:
        """A surviving RHE record drives
        ``write_scalar_parameters`` -- under ``dry_run=True`` it must defer
        the write while still recording the path, proving the second write
        seam (outside the ``_write_json``/``_write_parquet`` closures) is
        dry-run-aware too."""
        report_out: list[ConversionReport] = []
        dst = _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            to_generic=(_synthetic_rhe_record(),),
            dry_run=True,
            report_out=report_out,
        )

        assert not (dst / "constraints" / "generic_parameters.json").exists()
        [report] = report_out
        assert (
            str(dst / "constraints" / "generic_parameters.json")
            in report.would_write_paths
        )

    def test_real_run_failure_clears_partial_writes(self, tmp_path: Path) -> None:
        """A mid-conversion failure on a real run removes the known outputs
        already written before the raise, and the directory the run created
        for them."""
        from novomodelo_bridge.decomp import pipeline as decomp_pipeline

        dst = tmp_path / "case"

        def _fake_impl(*args: object, **kwargs: object) -> ConversionReport:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "config.json").write_text("{}", encoding="utf-8")
            raise ValueError("boom")

        with (
            patch.object(
                decomp_pipeline, "_convert_decomp_case_impl", side_effect=_fake_impl
            ),
            pytest.raises(ValueError, match="boom"),
        ):
            decomp_pipeline.convert_decomp_case(tmp_path / "src", dst)

        assert not dst.exists()

    def test_dry_run_failure_preserves_pre_existing_dst_contents(
        self, tmp_path: Path
    ) -> None:
        """A dry-run failure must never clear ``dst``: it wrote nothing, and
        ``dst`` may be a pre-existing populated directory the user never
        asked to clear. ``config.json`` is one of ``clear_dst_contents``'s
        own removal-list names, so its survival proves cleanup was skipped
        entirely, not merely that this particular name was spared.

        ``force=True`` here only clears the unrelated non-empty-``dst``
        refusal guard (now checked up front by ``convert_decomp_case``
        itself, ahead of the mocked impl) so this test can reach and isolate
        the failure-clearing behavior under ``dry_run`` that it actually
        targets; see ``test_real_run_against_populated_dst_refuses_without_clearing``
        for the refusal-guard behavior on its own."""
        from novomodelo_bridge.decomp import pipeline as decomp_pipeline

        dst = tmp_path / "case"
        dst.mkdir()
        existing = dst / "config.json"
        existing.write_text("keep me", encoding="utf-8")

        def _fake_impl(*args: object, **kwargs: object) -> ConversionReport:
            raise ValueError("boom")

        with (
            patch.object(
                decomp_pipeline, "_convert_decomp_case_impl", side_effect=_fake_impl
            ),
            pytest.raises(ValueError, match="boom"),
        ):
            decomp_pipeline.convert_decomp_case(
                tmp_path / "src", dst, dry_run=True, force=True
            )

        assert existing.read_text(encoding="utf-8") == "keep me"

    def test_force_preclears_stale_decomp_artifacts(self, tmp_path: Path) -> None:
        """A successful ``--force`` re-run over a populated ``dst`` pre-clears
        the previous case's full artifact set first, so a conditional
        artifact the new run does not reproduce (the legacy
        ``post_study_stages.json`` and ``initial_conditions.json``,
        ``boundary/``) cannot survive on top of the fresh case."""
        from novomodelo_bridge.decomp import pipeline as decomp_pipeline

        dst = tmp_path / "case"
        dst.mkdir()
        post_study = dst / "post_study_stages.json"
        post_study.write_text("{}", encoding="utf-8")
        initial = dst / "initial_conditions.json"
        initial.write_text("{}", encoding="utf-8")
        boundary = dst / "boundary"
        boundary.mkdir()
        (boundary / "metadata.json").write_text("{}", encoding="utf-8")

        def _fake_impl(*args: object, **kwargs: object) -> ConversionReport:
            return ConversionReport()

        with patch.object(
            decomp_pipeline, "_convert_decomp_case_impl", side_effect=_fake_impl
        ):
            decomp_pipeline.convert_decomp_case(tmp_path / "src", dst, force=True)

        assert not post_study.exists()
        assert not initial.exists()
        assert not boundary.exists()

    def test_force_dry_run_preserves_stale_decomp_artifacts(
        self, tmp_path: Path
    ) -> None:
        """``--force --dry-run`` over the same populated ``dst`` must not
        pre-clear: a dry run never mutates ``dst``."""
        from novomodelo_bridge.decomp import pipeline as decomp_pipeline

        dst = tmp_path / "case"
        dst.mkdir()
        post_study = dst / "post_study_stages.json"
        post_study.write_text("{}", encoding="utf-8")
        boundary = dst / "boundary"
        boundary.mkdir()
        (boundary / "metadata.json").write_text("{}", encoding="utf-8")

        def _fake_impl(*args: object, **kwargs: object) -> ConversionReport:
            return ConversionReport()

        with patch.object(
            decomp_pipeline, "_convert_decomp_case_impl", side_effect=_fake_impl
        ):
            decomp_pipeline.convert_decomp_case(
                tmp_path / "src", dst, force=True, dry_run=True
            )

        assert post_study.exists()
        assert boundary.exists()

    def test_real_run_against_populated_dst_refuses_without_clearing(
        self, tmp_path: Path
    ) -> None:
        """Without ``force`` a populated ``dst`` is refused before the
        conversion's failure rollback could delete the case it holds."""
        from novomodelo_bridge.core.errors import OutputExistsError
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        dst = tmp_path / "case"
        dst.mkdir()
        existing = dst / "config.json"
        existing.write_bytes(b"keep me")

        with pytest.raises(OutputExistsError, match="already holds files"):
            convert_decomp_case(tmp_path / "src", dst)

        assert existing.read_bytes() == b"keep me"

    def test_clear_dst_contents_removes_decomp_only_artifacts(
        self, tmp_path: Path
    ) -> None:
        """The DECOMP set clears the shared artifacts, both generations of the
        boundary file and the ``boundary/`` tree."""
        from novomodelo_bridge.core.conversion import clear_dst_contents
        from novomodelo_bridge.decomp.pipeline import DECOMP_CLEARED_ARTIFACTS

        dst = tmp_path / "dst"
        dst.mkdir()
        post_study = dst / "post_study_stages.json"
        post_study.write_text("{}", encoding="utf-8")
        initial = dst / "initial_conditions.json"
        initial.write_text("{}", encoding="utf-8")
        boundary_conditions = dst / "boundary_conditions.json"
        boundary_conditions.write_text("{}", encoding="utf-8")
        boundary = dst / "boundary"
        boundary.mkdir()
        (boundary / "metadata.json").write_text("{}", encoding="utf-8")
        config = dst / "config.json"
        config.write_text("{}", encoding="utf-8")
        notes = dst / "notes.txt"
        notes.write_text("keep me", encoding="utf-8")

        clear_dst_contents(dst, DECOMP_CLEARED_ARTIFACTS)

        assert not post_study.exists()
        assert not initial.exists()
        assert not boundary_conditions.exists()
        assert not boundary.exists()
        assert not config.exists()
        assert notes.exists()

    def test_newave_cleared_set_leaves_decomp_only_artifacts(
        self, tmp_path: Path
    ) -> None:
        """Regression: the NEWAVE set does not name the DECOMP-only
        ``boundary/`` tree, so it survives a NEWAVE-set clear."""
        from novomodelo_bridge.core.conversion import clear_dst_contents
        from novomodelo_bridge.newave.pipeline import NEWAVE_CLEARED_ARTIFACTS

        dst = tmp_path / "dst"
        dst.mkdir()
        boundary = dst / "boundary"
        boundary.mkdir()
        (boundary / "metadata.json").write_text("{}", encoding="utf-8")
        config = dst / "config.json"
        config.write_text("{}", encoding="utf-8")

        clear_dst_contents(dst, NEWAVE_CLEARED_ARTIFACTS)

        assert boundary.exists()
        assert not config.exists()


class TestSpecialConstraintSurfaces:
    """FE/RHA/LIBs special-constraint surfaces are reported through the
    structured ``Diagnostic`` sink, and the DECOMP pipeline emits no flat
    ``deferred at this milestone`` warning (nothing, including ``VI`` water
    travel time, is held back at a milestone).
    """

    def test_no_milestone_deferral_warning_is_emitted(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No ``deferred at this milestone`` warning fires: nothing is held
        back at a milestone, including a deck carrying a ``VI`` register."""
        with caplog.at_level(
            logging.WARNING, logger="novomodelo_bridge.decomp.pipeline"
        ):
            _run_cadastro_pipeline(tmp_path, ac_volmax_frame=None)

        assert not [
            r for r in caplog.records if "deferred at this milestone" in r.message
        ]

    def test_rha_is_reported_through_the_dx_sink(self, tmp_path: Path) -> None:
        """A deck with an RHA surface reports it exactly once through
        the structured ``Diagnostic``s.

        ``convert_decomp_case`` owns its own top-level ``dx.collect()``, so the
        assertion reads ``_run_cadastro_pipeline``'s ``diagnostics_out`` rather
        than an outer ``dx.collect()`` (which would be shadowed and see
        nothing)."""
        from novomodelo_bridge.core import diagnostics as dx

        rha_diagnostic = dx.Diagnostic(
            code="decomp-rha-family-unconverted",
            severity=dx.Severity.WARNING,
            category="Special constraints",
            title="RHA family not converted",
            summary="synthetic RHA finding",
        )

        collected: list[dx.Diagnostic] = []
        _run_cadastro_pipeline(
            tmp_path,
            ac_volmax_frame=None,
            rha_detection=rha_diagnostic,
            diagnostics_out=collected,
        )

        assert [d.code for d in collected].count("decomp-rha-family-unconverted") == 1


def test_a_refused_pumping_bound_names_the_station_by_its_ue_code() -> None:
    row = ResolvedRow(
        family="pumping",
        entity_id=30,
        stage_id=0,
        block_id=None,
        axis="flow",
        lower=1.0,
        upper=2.0,
    )

    assert _bound_entity(row, DecompIdMap(bus_codes=(), bus_names=()), {}, None) == (
        "pumping station 30"
    )


class TestDiversionChannels:
    """``_diversion_channels`` gives every hydro whose resolved diversion can be
    positive the channel to its source-model diversion target, so novomodelo credits
    the diverted water to the receiving plant."""

    @staticmethod
    def _id_map() -> DecompIdMap:
        # A hydro takes its deck code as id: 118 -> 118, 119 -> 119.
        return DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(118, 119))

    @staticmethod
    def _effective(diversions: dict, n_stages: int = 2) -> EffectiveCadastro:
        return EffectiveCadastro(
            base=pd.DataFrame(),
            n_stages=n_stages,
            stage_varying={},
            diversions=diversions,
        )

    @staticmethod
    def _bounds(
        rows: list[tuple[int, float | None, float | None]],
    ) -> pa.Table:
        return pa.table(
            {
                "hydro_id": pa.array([r[0] for r in rows], type=pa.int32()),
                "min_diversion_m3s": pa.array([r[1] for r in rows], type=pa.float64()),
                "max_diversion_m3s": pa.array([r[2] for r in rows], type=pa.float64()),
            }
        )

    def _resolve(self, rows: list, diversions: dict) -> DiversionChannels:
        return _diversion_channels(
            self._bounds(rows),
            self._id_map(),
            self._effective(diversions),
        )

    def test_floored_hydro_with_limit_gets_the_limit(self) -> None:
        channel = DiversionChannel(downstream=119, limit=100.0)
        result = self._resolve([(118, 6.0, 6.0)], {118: (channel, channel)})
        assert result == DiversionChannels(
            {118: {"downstream_id": 119, "max_flow_m3s": 100.0}}, []
        )

    def test_ceiling_only_hydro_gets_a_channel(self) -> None:
        channel = DiversionChannel(downstream=119, limit=100.0)
        result = self._resolve([(118, 0.0, 25.0)], {118: (channel, channel)})
        assert result.channels == {118: {"downstream_id": 119, "max_flow_m3s": 100.0}}
        assert result.dropped == []

    def test_target_without_limit_gets_an_unlimited_channel(self) -> None:
        channel = DiversionChannel(downstream=119, limit=None)
        result = self._resolve(
            [(118, 0.0, 25.0), (118, 0.0, 34.0), (118, None, None)],
            {118: (channel, channel)},
        )
        assert result.channels == {118: {"downstream_id": 119, "max_flow_m3s": None}}

    def test_floor_with_target_without_limit_resolves(self) -> None:
        channel = DiversionChannel(downstream=119, limit=None)
        result = self._resolve([(118, 6.0, None)], {118: (channel, channel)})
        assert result == DiversionChannels(
            {118: {"downstream_id": 119, "max_flow_m3s": None}}, []
        )

    def test_no_limit_value_gets_an_unlimited_channel(self) -> None:
        channel = DiversionChannel(downstream=119, limit=9_999_999.0)
        result = self._resolve([(118, 6.0, 6.0)], {118: (channel, channel)})
        assert result.channels == {118: {"downstream_id": 119, "max_flow_m3s": None}}

    def test_zero_limit_closes_a_ceiling(self) -> None:
        channel = DiversionChannel(downstream=119, limit=0.0)
        result = self._resolve([(118, 0.0, 25.0)], {118: (channel, channel)})
        assert result == DiversionChannels({}, [118])

    def test_floored_hydro_without_target_gets_no_channel_and_is_kept(self) -> None:
        result = self._resolve([(118, 6.0, 6.0)], {})
        assert result == DiversionChannels({}, [])

    def test_floor_with_target_outside_the_case_gets_no_channel(self) -> None:
        channel = DiversionChannel(downstream=999, limit=100.0)
        result = self._resolve([(118, 6.0, 6.0)], {118: (channel, channel)})
        assert result == DiversionChannels({}, [])

    def test_ceiling_with_target_outside_the_case_is_dropped(self) -> None:
        channel = DiversionChannel(downstream=999, limit=None)
        result = self._resolve([(118, 0.0, 25.0)], {118: (channel, channel)})
        assert result == DiversionChannels({}, [118])

    def test_closed_diversion_gets_no_channel(self) -> None:
        channel = DiversionChannel(downstream=119, limit=100.0)
        result = self._resolve([(118, 0.0, 0.0)], {118: (channel, channel)})
        assert result == DiversionChannels({}, [])

    def test_absent_diversion_columns_return_empty(self) -> None:
        table = pa.table({"hydro_id": pa.array([118], type=pa.int32())})
        result = _diversion_channels(table, self._id_map(), self._effective({}))
        assert result == DiversionChannels({}, [])


class TestCloseDiversion:
    """``_close_diversion`` zeroes the ceiling of a hydro whose diversion
    target is outside the case, so novomodelo keeps that water in its own river."""

    def test_closes_only_the_listed_hydros(self) -> None:
        table = pa.table(
            {
                "hydro_id": pa.array([0, 0, 1], type=pa.int32()),
                "max_diversion_m3s": pa.array([25.0, None, 34.0], type=pa.float64()),
            }
        )
        closed = _close_diversion(table, [0])
        assert closed.column("max_diversion_m3s").to_pylist() == [0.0, None, 34.0]
        assert closed.schema == table.schema


class TestDiversionChannelDroppedDiagnostic:
    """The WARNING for a closed diversion names the plant, its target and the
    ceiling that was closed, in text a pip-installed user can act on."""

    def _diagnostic(self) -> Diagnostic:
        channel = DiversionChannel(downstream=999, limit=None)
        table = pa.table(
            {
                "hydro_id": pa.array([180, 180], type=pa.int32()),
                "max_diversion_m3s": pa.array([25.0, 20.0], type=pa.float64()),
            }
        )
        return _diversion_channel_dropped_diagnostic(
            table,
            [180],
            DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(180,)),
            EffectiveCadastro(
                base=pd.DataFrame(),
                n_stages=1,
                stage_varying={},
                diversions={180: (channel,)},
            ),
            {"hydros": [{"id": 180, "name": "TOCOS"}]},
        )

    def test_table_names_plant_target_and_ceiling(self) -> None:
        diagnostic = self._diagnostic()
        assert diagnostic.code == "decomp-diversion-channel-dropped"
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [[180, "TOCOS", 999, 25.0]]

    def test_remediation_has_no_repo_internal_references(self) -> None:
        text = f"{self._diagnostic().summary} {self._diagnostic().remediation}"
        for leak in ("docs/", "plans/", "~/git", "ticket-", "epic-", "_"):
            assert leak not in text


class TestBaseDiversionChannels:
    """``_base_diversion_channels`` models the BASE ``desvio`` diversions that
    carry no QDES flow bound (e.g. MOXOTO -> P.AFONSO 4): without a channel
    novomodelo closes the diversion column and the downstream plant is stranded."""

    @staticmethod
    def _id_map() -> DecompIdMap:
        # 173 (MOXOTO source) and 175 (P.AFONSO 4 receiver) are their own ids.
        return DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(173, 175))

    @staticmethod
    def _effective(diversions: dict, n_stages: int = 2) -> EffectiveCadastro:
        return EffectiveCadastro(
            base=pd.DataFrame(),
            n_stages=n_stages,
            stage_varying={},
            diversions=diversions,
        )

    def _channels(self, diversions: dict, already_bounded_ids: set[int]) -> dict:
        return _base_diversion_channels(
            self._effective(diversions), self._id_map(), already_bounded_ids
        )

    def test_base_channel_has_no_limit(self) -> None:
        channel = DiversionChannel(downstream=175, limit=None)
        channels = self._channels({173: (channel, channel)}, set())
        assert channels == {173: {"downstream_id": 175, "max_flow_m3s": None}}

    def test_ac_limit_channel_uses_the_explicit_limit(self) -> None:
        channel = DiversionChannel(downstream=175, limit=500.0)
        channels = self._channels({173: (channel, channel)}, set())
        assert channels == {173: {"downstream_id": 175, "max_flow_m3s": 500.0}}

    def test_no_limit_value_has_no_limit(self) -> None:
        channel = DiversionChannel(downstream=175, limit=10_000_000.0)
        channels = self._channels({173: (channel, channel)}, set())
        assert channels == {173: {"downstream_id": 175, "max_flow_m3s": None}}

    def test_zero_limit_is_skipped(self) -> None:
        channel = DiversionChannel(downstream=175, limit=0.0)
        assert self._channels({173: (channel, channel)}, set()) == {}

    def test_already_bounded_source_is_skipped(self) -> None:
        channel = DiversionChannel(downstream=175, limit=None)
        assert self._channels({173: (channel, channel)}, {173}) == {}

    def test_unmapped_downstream_is_skipped(self) -> None:
        channel = DiversionChannel(downstream=999, limit=None)
        assert self._channels({173: (channel, channel)}, set()) == {}

    def test_no_diversion_returns_empty(self) -> None:
        assert self._channels({}, set()) == {}

    def _couple(self, diversions: dict) -> tuple[dict, list[Diagnostic]]:
        effective = self._effective(diversions)
        base = _base_diversion_channels(effective, self._id_map(), set())
        hydros = {
            "hydros": [{"id": 173, "name": "MOXOTO"}, {"id": 175, "name": "P.AFONSO 4"}]
        }
        bounds = pa.table({"hydro_id": pa.array([173, 175], type=pa.int32())})
        with collect() as collected:
            _couple_diversion_channels(bounds, hydros, base, self._id_map(), effective)
        return hydros, collected

    def test_coupled_base_channel_is_noted_with_its_target(self) -> None:
        channel = DiversionChannel(downstream=175, limit=None)
        hydros, collected = self._couple({173: (channel, channel)})
        assert hydros["hydros"][0]["diversion"] == {
            "downstream_id": 175,
            "max_flow_m3s": None,
        }
        [diagnostic] = collected
        assert diagnostic.code == "decomp-base-diversion-modeled"
        assert diagnostic.severity is Severity.INFO
        assert diagnostic.title.endswith("(1)")
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [[173, "MOXOTO", 175, "P.AFONSO 4", "none"]]

    def test_coupled_ac_limit_is_noted_as_the_channel_limit(self) -> None:
        channel = DiversionChannel(downstream=175, limit=500.0)
        _, collected = self._couple({173: (channel, channel)})
        [diagnostic] = collected
        assert diagnostic.code == "decomp-base-diversion-modeled"
        assert diagnostic.table is not None
        assert diagnostic.table.rows == [[173, "MOXOTO", 175, "P.AFONSO 4", 500.0]]

    def test_no_base_channel_notes_nothing(self) -> None:
        hydros, collected = self._couple({})
        assert collected == []
        assert all("diversion" not in hydro for hydro in hydros["hydros"])


class TestMiniDeckDiversionChannels:
    """The committed mini deck converts its diversions with the source model's
    limits: an ``AC DESVIO`` flow stays, its "no limit" value and a base
    ``desvio`` carry none."""

    def test_channels_and_their_limits(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        report = convert_decomp_case(decomp_mini_deck, tmp_path / "out")
        hydros = json.loads(
            (tmp_path / "out" / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"]
        limits = {
            h["name"]: h["diversion"]["max_flow_m3s"]
            for h in hydros
            if h.get("diversion") is not None
        }
        assert limits["BILLINGS"] == 100.0
        assert limits["PIMENTAL"] is None
        assert limits["MOXOTO"] is None
        (unlimited,) = [
            d for d in report.diagnostics if d.code == "diversion-channel-unlimited"
        ]
        assert unlimited.table is not None
        assert unlimited.table.rows == [[314, "PIMENTAL", 288, "BELO MONTE", "9999999"]]


class TestMiniDeckRecentObservations:
    """The committed mini deck (rv2, study start 2026-03-14, operative month
    March) seeds every converted plant with the observed inflows that precede
    the study, read on the plant's coupling gauge."""

    def test_every_converted_plant_carries_the_deck_months_and_elapsed_weeks(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        out = tmp_path / "out"
        convert_decomp_case(decomp_mini_deck, out)
        hydros = json.loads(
            (out / "system" / "hydros.json").read_text(encoding="utf-8")
        )["hydros"]
        boundary_hydros = json.loads(
            (out / "boundary_conditions.json").read_text(encoding="utf-8")
        )["hydros"]

        by_plant = {
            entry["hydro_id"]: entry["recent_inflows"]
            for entry in boundary_hydros
            if "recent_inflows" in entry
        }
        assert set(by_plant) == {hydro["id"] for hydro in hydros}

        operative_month = "2026-03-01"
        month_starts = [
            month.date().isoformat()
            for month in pd.date_range("2025-04-01", "2026-02-01", freq="MS")
        ]
        for plant in by_plant.values():
            ordered = sorted(plant, key=lambda window: window["start_date"])
            monthly = [w for w in ordered if w["start_date"] < operative_month]
            weekly = [w for w in ordered if w["start_date"] >= operative_month]
            assert [w["start_date"] for w in monthly] == month_starts
            assert all(
                w["start_date"].endswith("-01") and w["end_date"].endswith("-01")
                for w in monthly
            )
            assert len(weekly) == 2
            assert [w["end_date"] for w in ordered[:-1]] == [
                w["start_date"] for w in ordered[1:]
            ]
            assert weekly[0]["start_date"] == operative_month
            assert weekly[-1]["end_date"] == "2026-03-14"

        (itaipu,) = [h["id"] for h in hydros if h["name"] == "ITAIPU"]
        last_week = [w for w in by_plant[itaipu] if w["end_date"] == "2026-03-14"]
        assert [w["value_m3s"] for w in last_week] == [1406.0]

    def test_a_deck_without_observations_reports_it_once(
        self,
        decomp_mini_deck: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        monkeypatch.setattr(
            "novomodelo_bridge.decomp.scenarios.convert_recent_observation_windows",
            lambda *_args, **_kwargs: [],
        )
        out = tmp_path / "out"
        report = convert_decomp_case(decomp_mini_deck, out)

        absent = [
            d for d in report.diagnostics if d.code == "decomp-inflow-history-absent"
        ]
        assert len(absent) == 1
        boundary_hydros = json.loads(
            (out / "boundary_conditions.json").read_text(encoding="utf-8")
        )["hydros"]
        assert not [entry for entry in boundary_hydros if "recent_inflows" in entry]

    def test_a_deck_with_observations_does_not_report_their_absence(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        report = convert_decomp_case(decomp_mini_deck, tmp_path / "out")

        assert not [
            d for d in report.diagnostics if d.code == "decomp-inflow-history-absent"
        ]

    def test_dry_run_routes_the_seed_through_the_case_writer(
        self,
        decomp_mini_deck: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        written: list[tuple[str, dict]] = []
        original = CaseWriter.write_json

        def spy(self: CaseWriter, relpath: str, data: dict) -> None:
            written.append((relpath, data))
            original(self, relpath, data)

        monkeypatch.setattr(CaseWriter, "write_json", spy)
        dst = tmp_path / "out"
        report = convert_decomp_case(decomp_mini_deck, dst, dry_run=True)

        assert not dst.exists()
        assert str(dst / "boundary_conditions.json") in report.would_write_paths
        [payload] = [
            data for relpath, data in written if relpath == "boundary_conditions.json"
        ]
        assert any("recent_inflows" in entry for entry in payload["hydros"])


class TestMiniDeckItaipuFrequencyBounds:
    """The mini deck's 50/60 Hz ``RE`` records on Itaipu bound its two unit
    groups; the plant row carries only the two halves' summed available power
    (7000 MW × ``MP`` × ``FD`` each), so novomodelo's plant cap never limits the
    sum of both halves to one half's limit.

    Each group's ceiling is the lowest of its sector's 7000 MW × ``MP`` × ``FD``,
    its ``RE`` upper limit and its ``RI`` maximum, and its floor the higher of
    the ``RI`` and ``RE`` lower limits, per stage and block. The deck's 50 Hz
    half has every source winning somewhere: ``MP`` (0.929, 0.900, 0.947), the
    ``FD`` of 0.877 on the last stage, ``LU 461`` and its stage-4 record, and
    ``RI 66``'s two records, as floor and as ceiling; the 60 Hz half takes its
    ``RI`` maximum on the last stage's second block."""

    def test_frequency_records_land_on_the_unit_groups(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        out = tmp_path / "out"
        convert_decomp_case(decomp_mini_deck, out)
        (itaipu,) = [
            h["id"]
            for h in json.loads(
                (out / "system" / "hydros.json").read_text(encoding="utf-8")
            )["hydros"]
            if h["name"] == "ITAIPU"
        ]
        plant = [
            row
            for row in pq.read_table(
                out / "constraints" / "hydro_bounds.parquet"
            ).to_pylist()
            if row["hydro_id"] == itaipu
        ]
        group_rows = [
            row
            for row in pq.read_table(
                out / "constraints" / "hydro_unit_group_bounds.parquet"
            ).to_pylist()
            if row["hydro_id"] == itaipu and row["block_id"] is not None
        ]

        assert all(row["min_generation_mw"] is None for row in plant)
        assert [row["max_generation_mw"] for row in plant] == pytest.approx(
            [13503.0, 13300.0, 13629.0, 12278.0]
        )
        floor_50hz = [(4267.2, 4073.2, 3491.7)] * 3 + [(3818.2, 3645.2, 3130.7)]
        ceiling_50hz = [
            (6400.0, 6503.0, 6310.5),
            (6300.0, 6300.0, 6300.0),
            (6400.0, 6629.0, 6310.5),
            (6139.0, 6139.0, 5800.0),
        ]
        ceiling_60hz = [(7000.0,) * 3] * 3 + [(6139.0, 6000.0, 6139.0)]
        expected = {
            "min_generation_mw": {0: floor_50hz, 1: [(2000.0,) * 3] * 4},
            "max_generation_mw": {0: ceiling_50hz, 1: ceiling_60hz},
        }
        for column, per_group in expected.items():
            emitted = {
                (row["hydro_unit_group_id"], row["stage_id"], row["block_id"]): row[
                    column
                ]
                for row in group_rows
            }
            assert emitted == pytest.approx(
                {
                    (group, stage, block): grid[stage][block]
                    for group, grid in per_group.items()
                    for stage in range(4)
                    for block in range(3)
                }
            ), column

    def test_a_floor_above_the_unit_groups_capacity_is_kept_with_a_warning(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        """``RE 461`` raised to a 7500 MW floor on the first block, above the
        50 Hz group's 7000 MW and its available power, is written as the
        deck has it with one warning naming the record and the ceilings' sources,
        ``RE 561`` among them."""
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        deck = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, deck)
        dadger = deck / "dadger.rv2"
        text = dadger.read_text(encoding="latin-1")
        original = "LU  461   1      4267.20   7086.00"
        assert text.count(original) == 1
        dadger.write_text(
            text.replace(original, "LU  461   1      7500.00          "),
            encoding="latin-1",
        )

        out = tmp_path / "out"
        report = convert_decomp_case(deck, out)

        group_floors = {
            row["stage_id"]: row["min_generation_mw"]
            for row in pq.read_table(
                out / "constraints" / "hydro_unit_group_bounds.parquet"
            ).to_pylist()
            if row["hydro_unit_group_id"] == 0
            and row["block_id"] == 0
            and row["min_generation_mw"] == 7500.0
        }
        assert sorted(group_floors) == [0, 1, 2]
        (kept,) = [
            d
            for d in report.diagnostics
            if d.code == "decomp-bound-floor-above-ceiling"
        ]
        assert kept.severity is Severity.WARNING
        assert kept.table is not None
        assert kept.table.rows == [
            [
                66,
                "ITAIPU",
                "Unit group 0 generation (MW)",
                "RE 461",
                "available power or RI, RE 561",
                "0-2",
                7500.0,
                6300.0,
            ]
        ]


class TestMiniDeckFphaProductionModels:
    """The mini deck's FPHA plants fit their spillage coefficient over twice the
    largest ``mlt.dat`` mean of their ``AC NUMPOS`` gauge, and a plant whose
    turbined-flow limit is zero on a stage takes constant productivity 0.0
    there."""

    @staticmethod
    def _stage_ranges(out: Path) -> dict[str, list[dict]]:
        names = {
            h["id"]: h["name"]
            for h in json.loads(
                (out / "system" / "hydros.json").read_text(encoding="utf-8")
            )["hydros"]
        }
        models = json.loads(
            (out / "system" / "hydro_production_models.json").read_text(
                encoding="utf-8"
            )
        )["production_models"]
        return {names[m["hydro_id"]]: m["stage_ranges"] for m in models}

    def test_spillage_range_follows_the_numpos_gauge(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from idecomp.decomp import Mlt

        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        convert_decomp_case(decomp_mini_deck, tmp_path / "out")
        ranges = self._stage_ranges(tmp_path / "out")
        means = Mlt.read(str(decomp_mini_deck / "mlt.dat")).valores
        assert means is not None

        def spillage_max(name: str) -> float | None:
            (value,) = {
                r["fpha_config"].get("spillage_fit_max_m3s") for r in ranges[name]
            }
            return value

        assert spillage_max("SOBRADINHO") == 2.0 * means["168"].max()
        assert spillage_max("PIMENTAL") == 2.0 * means["288"].max()
        assert spillage_max("BELO MONTE") is None

    def test_fitting_window_widens_from_the_weekly_to_the_monthly_band(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        convert_decomp_case(decomp_mini_deck, tmp_path / "out")
        weekly, monthly = self._stage_ranges(tmp_path / "out")["FURNAS"]
        assert (weekly["start_stage_id"], weekly["end_stage_id"]) == (0, 2)
        lo_w, hi_w = weekly["fpha_config"]["fitting_window"].values()
        lo_m, hi_m = monthly["fpha_config"]["fitting_window"].values()
        initial = (lo_w + hi_w) / 2.0
        assert initial - lo_m == pytest.approx(2.5 * (initial - lo_w))
        assert hi_w < hi_m

    def test_turbined_range_leaves_the_maintenance_factor_out(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        """PROMISSAO is under ``MP`` maintenance on every stage, so its fit
        range sits above the widest turbined limit it declares."""
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        convert_decomp_case(decomp_mini_deck, tmp_path / "out")
        ranges = self._stage_ranges(tmp_path / "out")
        assert all(
            r["fpha_config"]["turbined_fit_max_m3s"] > 0.0
            for plant in ranges.values()
            for r in plant
            if r["model"] == "fpha"
        )
        (promissao,) = [
            h
            for h in json.loads(
                (tmp_path / "out" / "system" / "hydros.json").read_text(
                    encoding="utf-8"
                )
            )["hydros"]
            if h["name"] == "PROMISSAO"
        ]
        (fit_max,) = {
            r["fpha_config"]["turbined_fit_max_m3s"] for r in ranges["PROMISSAO"]
        }
        assert fit_max > promissao["generation"]["max_turbined_m3s"]

    def test_zero_turbine_limit_stages_take_zero_constant_productivity(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        convert_decomp_case(decomp_mini_deck, tmp_path / "out")
        outage, fpha = self._stage_ranges(tmp_path / "out")["JACUI"]
        assert outage == {
            "start_stage_id": 0,
            "end_stage_id": 2,
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
        }
        assert (fpha["start_stage_id"], fpha["end_stage_id"], fpha["model"]) == (
            3,
            None,
            "fpha",
        )

    def test_deck_without_mlt_warns_and_keeps_novomodelo_default_range(
        self, decomp_mini_deck: Path, tmp_path: Path
    ) -> None:
        from novomodelo_bridge.decomp.pipeline import convert_decomp_case

        src = tmp_path / "deck"
        shutil.copytree(decomp_mini_deck, src)
        (src / "mlt.dat").unlink()
        index = src / "rv2"
        index.write_text(
            index.read_text(encoding="latin-1").replace("mlt.dat\n", ""),
            encoding="latin-1",
        )

        report = convert_decomp_case(src, tmp_path / "out")
        (warning,) = [d for d in report.diagnostics if d.code == "fpha-mlt-absent"]
        assert warning.severity is Severity.WARNING
        assert not any(
            "spillage_fit_max_m3s" in r.get("fpha_config", {})
            for plant in self._stage_ranges(tmp_path / "out").values()
            for r in plant
        )


#: 80 m at 0 hm³, rising 1 m per 100 hm³: cota ``c`` lies at ``100 * (c - 80)`` hm³.
_LINEAR_VOLUME_COTA = (80.0, 0.01, 0.0, 0.0, 0.0)
_DATED_FPHA, _UNDATED_FPHA, _DATED_CONSTANT = 1, 2, 3
_DATED_ID_MAP = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(1, 2, 3))
#: One ``COTVOL`` cota (m) per stage, inside the 81-92 m of the 100-1200 hm³ range,
#: and the volume (hm³) each lies at.
_STAGE_COTAS = (85.0, 85.0, 86.5, 87.0, 84.0)
_STAGE_VOLUMES = (500.0, 500.0, 650.0, 700.0, 400.0)
_INITIAL_VOLUME_HM3 = 600.0


def _stage_level_row(code: int) -> dict:
    row: dict = {
        "nome_usina": f"PLANT_{code}",
        "tipo_regulacao": "M",
        "volume_minimo": 100.0,
        "volume_maximo": 1200.0,
        "volume_referencia": 650.0,
        "posto": 0,
        "influencia_vertimento_canal_fuga": 1,
    }
    for i, coefficient in enumerate(_LINEAR_VOLUME_COTA):
        row[f"a{i}_volume_cota"] = coefficient
        row[f"a{i}_cota_area"] = 0.0
    return row


def _stage_level_effective(
    stage_cotas: Sequence[float | None] = _STAGE_COTAS,
    stage_varying: Mapping[tuple[int, str], tuple[float, ...]] | None = None,
) -> EffectiveCadastro:
    """Plants 1 and 3 with a dated ``COTVOL`` cota per stage, none on a
    ``None`` stage, plant 2 without."""
    base = pd.DataFrame(
        {code: _stage_level_row(code) for code in _DATED_ID_MAP.hydro_codes}
    ).T
    base.index.name = "codigo_usina"
    polynomials = tuple(
        _LINEAR_VOLUME_COTA if cota is None else (cota, 0.0, 0.0, 0.0, 0.0)
        for cota in stage_cotas
    )
    return EffectiveCadastro(
        base=base,
        n_stages=len(stage_cotas),
        stage_varying=dict(stage_varying or {}),
        cota_polynomials={_DATED_FPHA: polynomials, _DATED_CONSTANT: polynomials},
        stage_level_codes=frozenset({_DATED_FPHA, _DATED_CONSTANT}),
    )


def _stage_level_artifacts(
    tmp_path: Path, effective: EffectiveCadastro
) -> DecompCaseArtifacts:
    """Weekly stages, every plant's ``UH`` initial volume at 50 %, no ``FP``
    record and no ``mlt.dat``."""
    start = date(2026, 3, 7)
    calendar = [
        OperativeStage(
            index=i,
            start_date=start + timedelta(days=7 * i),
            end_date=start + timedelta(days=7 * (i + 1)),
            season_id=2,
            block_hours=(168.0,),
        )
        for i in range(effective.n_stages)
    ]
    uh = pd.DataFrame(
        [
            {"codigo_usina": code, "volume_inicial": 50.0}
            for code in _DATED_ID_MAP.hydro_codes
        ]
    )
    return DecompCaseArtifacts(
        case=make_decomp_case(tmp_path, calendar=calendar, mlt=None),
        id_map=_DATED_ID_MAP,
        dadger=cast("Dadger", SimpleNamespace(fp=lambda df: None, uh=lambda df: uh)),
        calendar=calendar,
        vazoes=cast("Vazoes", object()),
        effective=effective,
        stage_volumes=stage_level_volumes(effective, _DATED_ID_MAP.hydro_codes),
        fan_probabilities=[1.0],
        tx=0.1,
    )


#: The first four ``_STAGE_COTAS``, the ``COTVOL`` in force from stage 2 only.
_COTVOL_FROM_STAGE_2 = (None, None, *_STAGE_COTAS[2:4])

#: An ``AC VOLMIN = VOLMAX`` level (hm³) per stage, and the ``COTVOL`` cota
#: (m) the linear cadastro polynomial reads at each.
_CHANGING_LEVELS = (450.0, 520.0)
_CHANGING_LEVEL_COTAS = (84.5, 85.2)


def _changing_level_effective() -> EffectiveCadastro:
    """Plants 1 and 3 held at a level that changes between the two stages."""
    return _stage_level_effective(
        _CHANGING_LEVEL_COTAS,
        stage_varying={
            (code, param): _CHANGING_LEVELS
            for code in (_DATED_FPHA, _DATED_CONSTANT)
            for param in ("volume_minimo", "volume_maximo")
        },
    )


class TestDatedCotvolStageModels:
    """A plant in the per-stage level selection is fit at each stage's volume
    and every one of its stage models references that volume; a plant outside
    it keeps its band around the initial volume."""

    _FPHA_CODES = frozenset({_DATED_FPHA, _UNDATED_FPHA})

    @classmethod
    def _stage_models(
        cls, artifacts: DecompCaseArtifacts, turbine_limits: TurbineLimits | None = None
    ) -> dict[int, list[dict]]:
        with collect():
            return _fpha_stage_models(
                artifacts,
                set(cls._FPHA_CODES),
                dict.fromkeys(_DATED_ID_MAP.hydro_codes, _INITIAL_VOLUME_HM3),
                turbine_limits
                or flat_turbine_limits(_DATED_ID_MAP, artifacts.effective.n_stages),
            )

    def test_each_stage_is_fit_at_its_own_cotvol_volume(self, tmp_path: Path) -> None:
        effective = _stage_level_effective()
        models = self._stage_models(_stage_level_artifacts(tmp_path, effective))
        volumes = [
            volume.volume_hm3
            for volume in plant_stage_volumes(effective, _DATED_FPHA)
            if volume is not None
        ]
        assert volumes == pytest.approx(_STAGE_VOLUMES, abs=1e-6)
        assert len(set(volumes)) > 1
        for model, volume in zip(models[_DATED_FPHA], volumes, strict=True):
            window = model["fpha_config"]["fitting_window"]
            assert window["volume_min_hm3"] == pytest.approx(volume, abs=1e-9)
            assert window["volume_max_hm3"] == pytest.approx(volume, abs=1e-9)

    def test_each_stage_references_its_own_cotvol_volume(self, tmp_path: Path) -> None:
        effective = _stage_level_effective()
        models = self._stage_models(_stage_level_artifacts(tmp_path, effective))
        for model, volume in zip(
            models[_DATED_FPHA],
            plant_stage_volumes(effective, _DATED_FPHA),
            strict=True,
        ):
            assert volume is not None
            assert model["reference_volume"]["volume_hm3"] == pytest.approx(
                volume.volume_hm3, abs=1e-9
            )

    def test_a_cotvol_below_the_minimum_volume_cota_is_fit_on_the_prolonged_polynomial(
        self, tmp_path: Path
    ) -> None:
        effective = _stage_level_effective((80.5, *_STAGE_COTAS[1:]))
        first = self._stage_models(_stage_level_artifacts(tmp_path, effective))[
            _DATED_FPHA
        ][0]
        stage = plant_stage_volumes(effective, _DATED_FPHA)[0]
        assert stage is not None
        assert stage.extended_side == "below"
        assert first["fpha_config"]["fitting_window"] == {
            "volume_min_hm3": pytest.approx(50.0, abs=1e-6),
            "volume_max_hm3": pytest.approx(50.0, abs=1e-6),
        }

    def test_a_level_that_changes_over_the_horizon_pins_each_stage_model(
        self, tmp_path: Path
    ) -> None:
        effective = _changing_level_effective()
        models = self._stage_models(_stage_level_artifacts(tmp_path, effective))
        for model, level in zip(models[_DATED_FPHA], _CHANGING_LEVELS, strict=True):
            assert model["fpha_config"]["fitting_window"] == {
                "volume_min_hm3": level,
                "volume_max_hm3": level,
            }
            assert model["reference_volume"] == {"volume_hm3": level}

    def test_a_level_that_changes_over_the_horizon_references_each_stage_volume(
        self, tmp_path: Path
    ) -> None:
        effective = _changing_level_effective()
        artifacts = _stage_level_artifacts(tmp_path, effective)
        outage_last = TurbineLimits(
            {(code, 0): (100.0, 0.0) for code in _DATED_ID_MAP.hydro_codes},
            fit_maxima=dict.fromkeys(_DATED_ID_MAP.hydro_codes, (100.0, 100.0)),
        )
        outage = self._stage_models(artifacts, outage_last)[_DATED_FPHA][1]
        constant = _stage_level_constant_models(artifacts, set(self._FPHA_CODES))
        assert outage == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
            "reference_volume": {"volume_hm3": _CHANGING_LEVELS[1]},
        }
        assert constant[_DATED_CONSTANT] == [
            {
                "model": "constant_productivity",
                "reference_volume": {"volume_hm3": level},
            }
            for level in _CHANGING_LEVELS
        ]

    def test_a_plant_without_a_dated_cotvol_keeps_its_band_and_initial_volume(
        self, tmp_path: Path
    ) -> None:
        artifacts = _stage_level_artifacts(tmp_path, _stage_level_effective())
        models = self._stage_models(artifacts)[_UNDATED_FPHA]
        windows = volume_window_rule(artifacts.dadger, artifacts.calendar)
        assert models == [
            {
                "model": "fpha",
                "fpha_config": fpha_config(
                    artifacts.effective,
                    None,
                    _UNDATED_FPHA,
                    stage.index,
                    windows,
                    turbined_fit_max_m3s=100.0,
                ),
                "reference_volume": {"volume_hm3": _INITIAL_VOLUME_HM3},
            }
            for stage in artifacts.calendar
        ]
        band = models[0]["fpha_config"]["fitting_window"]
        assert band["volume_min_hm3"] < band["volume_max_hm3"]

    def test_an_outage_stage_keeps_the_cotvol_reference_volume(
        self, tmp_path: Path
    ) -> None:
        effective = _stage_level_effective()
        n_stages = effective.n_stages
        outage_first = TurbineLimits(
            {
                (code, 0): (0.0, *(100.0,) * (n_stages - 1))
                for code in _DATED_ID_MAP.hydro_codes
            },
            fit_maxima=dict.fromkeys(_DATED_ID_MAP.hydro_codes, (100.0,) * n_stages),
        )
        models = self._stage_models(
            _stage_level_artifacts(tmp_path, effective), outage_first
        )
        stage = plant_stage_volumes(effective, _DATED_FPHA)[0]
        assert stage is not None
        assert models[_DATED_FPHA][0] == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
            "reference_volume": {
                "volume_hm3": pytest.approx(stage.volume_hm3, abs=1e-9)
            },
        }
        assert models[_UNDATED_FPHA][0] == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
        }

    def test_a_dated_cotvol_plant_outside_fpha_references_each_stage_volume(
        self, tmp_path: Path
    ) -> None:
        artifacts = _stage_level_artifacts(tmp_path, _stage_level_effective())
        document = convert_production_models(
            _DATED_ID_MAP,
            {
                **self._stage_models(artifacts),
                **_stage_level_constant_models(artifacts, set(self._FPHA_CODES)),
            },
        )
        (model,) = [
            m
            for m in document["production_models"]
            if m["hydro_id"] == _DATED_ID_MAP.hydro_id(_DATED_CONSTANT)
        ]
        volumes = [
            volume.volume_hm3
            for volume in plant_stage_volumes(artifacts.effective, _DATED_CONSTANT)
            if volume is not None
        ]
        assert volumes == pytest.approx(_STAGE_VOLUMES, abs=1e-6)
        assert model["stage_ranges"] == [
            {
                "start_stage_id": start,
                "end_stage_id": end,
                "model": "constant_productivity",
                "reference_volume": {"volume_hm3": volumes[start]},
            }
            for start, end in ((0, 1), (2, 2), (3, 3), (4, None))
        ]

    def test_a_stage_without_a_rule_keeps_the_common_fpha_model(
        self, tmp_path: Path
    ) -> None:
        artifacts = _stage_level_artifacts(
            tmp_path, _stage_level_effective(_COTVOL_FROM_STAGE_2)
        )
        models = self._stage_models(artifacts)[_DATED_FPHA]
        windows = volume_window_rule(artifacts.dadger, artifacts.calendar)
        assert models[:2] == [
            {
                "model": "fpha",
                "fpha_config": fpha_config(
                    artifacts.effective,
                    None,
                    _DATED_FPHA,
                    stage.index,
                    windows,
                    turbined_fit_max_m3s=100.0,
                ),
                "reference_volume": {"volume_hm3": _INITIAL_VOLUME_HM3},
            }
            for stage in artifacts.calendar[:2]
        ]
        band = models[0]["fpha_config"]["fitting_window"]
        assert band["volume_min_hm3"] < band["volume_max_hm3"]
        for model, volume in zip(models[2:], _STAGE_VOLUMES[2:4], strict=True):
            assert model["fpha_config"]["fitting_window"] == {
                "volume_min_hm3": pytest.approx(volume, abs=1e-6),
                "volume_max_hm3": pytest.approx(volume, abs=1e-6),
            }
            assert model["reference_volume"] == {
                "volume_hm3": pytest.approx(volume, abs=1e-6)
            }

    def test_an_outage_stage_without_a_rule_has_no_reference_volume(
        self, tmp_path: Path
    ) -> None:
        effective = _stage_level_effective(_COTVOL_FROM_STAGE_2)
        outage_first_and_third = TurbineLimits(
            {(code, 0): (0.0, 100.0, 0.0, 100.0) for code in _DATED_ID_MAP.hydro_codes},
            fit_maxima=dict.fromkeys(_DATED_ID_MAP.hydro_codes, (100.0,) * 4),
        )
        models = self._stage_models(
            _stage_level_artifacts(tmp_path, effective), outage_first_and_third
        )[_DATED_FPHA]
        assert models[0] == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
        }
        assert models[2] == {
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.0,
            "reference_volume": {
                "volume_hm3": pytest.approx(_STAGE_VOLUMES[2], abs=1e-6)
            },
        }

    def test_a_stage_without_a_rule_gets_a_bare_constant_model(
        self, tmp_path: Path
    ) -> None:
        artifacts = _stage_level_artifacts(
            tmp_path, _stage_level_effective(_COTVOL_FROM_STAGE_2)
        )
        document = convert_production_models(
            _DATED_ID_MAP,
            {
                **self._stage_models(artifacts),
                **_stage_level_constant_models(artifacts, set(self._FPHA_CODES)),
            },
        )
        (model,) = [
            m
            for m in document["production_models"]
            if m["hydro_id"] == _DATED_ID_MAP.hydro_id(_DATED_CONSTANT)
        ]
        assert model["stage_ranges"] == [
            {
                "start_stage_id": 0,
                "end_stage_id": 1,
                "model": "constant_productivity",
            },
            *(
                {
                    "start_stage_id": stage,
                    "end_stage_id": end,
                    "model": "constant_productivity",
                    "reference_volume": {
                        "volume_hm3": pytest.approx(_STAGE_VOLUMES[stage], abs=1e-6)
                    },
                }
                for stage, end in ((2, 2), (3, None))
            ),
        ]

    def test_only_dated_cotvol_plants_outside_fpha_take_constant_models(
        self, tmp_path: Path
    ) -> None:
        artifacts = _stage_level_artifacts(tmp_path, _stage_level_effective())
        assert _stage_level_constant_models(
            artifacts, set(self._FPHA_CODES)
        ).keys() == {_DATED_CONSTANT}
        assert (
            _stage_level_constant_models(artifacts, set(_DATED_ID_MAP.hydro_codes))
            == {}
        )


def _unrounded_evaporation_volumes(
    artifacts: DecompCaseArtifacts,
) -> dict[int, dict[int, float]]:
    return {
        code: monthly_reference_volumes(volumes, artifacts.calendar)
        for code, volumes in artifacts.stage_volumes.items()
    }


@pytest.mark.parametrize("digits", [4, DEFAULT_FLOAT_DIGITS])
def test_the_evaporation_volumes_are_rounded_as_the_case_json_is(
    tmp_path: Path, digits: int
) -> None:
    """The rounded volume is what the JSON writer writes back unchanged, so
    ``hydros.json`` and the geometry plateau rows hold one float."""
    artifacts = _stage_level_artifacts(tmp_path, _stage_level_effective())
    unrounded = _unrounded_evaporation_volumes(artifacts)

    volumes = _evaporation_volumes(artifacts, digits)

    assert volumes.keys() == {_DATED_FPHA, _DATED_CONSTANT}
    assert volumes == round_floats(unrounded, digits)
    assert round_floats(volumes, digits) == volumes


def test_without_float_digits_the_evaporation_volumes_are_unrounded(
    tmp_path: Path,
) -> None:
    artifacts = _stage_level_artifacts(tmp_path, _stage_level_effective())

    assert _evaporation_volumes(artifacts, None) == _unrounded_evaporation_volumes(
        artifacts
    )
