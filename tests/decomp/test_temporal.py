"""Tests for the DECOMP operative-calendar temporal conversion."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.core.errors import FieldParseError, UnsupportedSourceError
from novomodelo_bridge.decomp.converters.config import convert_config, convert_penalties
from novomodelo_bridge.decomp.temporal import (
    CVaRConfig,
    OperativeStage,
    build_node_graph,
    build_operative_calendar,
    convert_stages,
    operative_calendar_from_dadger,
    resolve_cvar,
    stage_records,
)
from tests.conftest import make_decomp_case

# rv0-shaped block hours: five operative weeks then the aggregated month.
_RV0_WEEK = [40.0, 48.0, 80.0]
_RV0_MONTH = [152.0, 184.0, 312.0]
_RV0_HOURS = [_RV0_WEEK] * 5 + [_RV0_MONTH]

_DP_SE = (
    "DP   1    1   3       45000.0      40.0   44000.0      48.0   43000.0      80.0"
)
_DP_SE_BLANK_DURATION_2 = (
    "DP   1    1   3       45000.0      40.0   44000.0             43000.0      80.0"
)
_DP_SE_NO_DURATION_3 = (
    "DP   1    1   3       45000.0      40.0   44000.0      48.0   43000.0"
)
_DP_S_BLANK_DURATION_2 = (
    "DP   1    2   3       15000.0      40.0   14000.0             13000.0      80.0"
)


class _StudyStart:
    dia, mes, ano = 31, 8, 2024


class _DpStub:
    """A deck stub whose ``DP`` register idecomp reads from a file."""

    dt = _StudyStart()

    def __init__(self, path: Path) -> None:
        self._dadger = Dadger.read(str(path))

    def dp(self, *, df: bool) -> object:
        return self._dadger.dp(df=df)


def _dp_stub(tmp_path: Path, *lines: str) -> _DpStub:
    """A deck stub whose ``DP`` register is read by idecomp from *lines*."""
    path = tmp_path / "dadger.rv0"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return _DpStub(path)


class TestBuildOperativeCalendar:
    def test_rv0_shape_dates_and_seasons(self) -> None:
        calendar = build_operative_calendar(date(2024, 8, 31), _RV0_HOURS)
        assert [s.start_date for s in calendar] == [
            date(2024, 8, 31),
            date(2024, 9, 7),
            date(2024, 9, 14),
            date(2024, 9, 21),
            date(2024, 9, 28),
            date(2024, 10, 5),
        ]
        assert calendar[-1].end_date == date(2024, 11, 1)
        # Weekly stages carry September (8); the monthly stage October (9) —
        # including the straddling head week (31/08) and tail week (28/09).
        assert [s.season_id for s in calendar] == [8, 8, 8, 8, 8, 9]
        assert calendar[0].total_hours == 168.0
        assert calendar[-1].total_hours == 648.0

    def test_rv3_shape(self) -> None:
        hours = [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
        calendar = build_operative_calendar(date(2026, 7, 18), hours)
        assert [s.start_date for s in calendar] == [
            date(2026, 7, 18),
            date(2026, 7, 25),
            date(2026, 8, 1),
        ]
        assert calendar[-1].end_date == date(2026, 9, 1)
        assert [s.season_id for s in calendar] == [6, 6, 7]

    def test_rv4_starts_on_a_week_that_ends_on_the_first(self) -> None:
        # July 2026 RV4: one operative week, 25/07 to 01/08, then August.
        hours = [[15.0, 64.0, 89.0], [63.0, 280.0, 401.0]]
        calendar = build_operative_calendar(date(2026, 7, 25), hours)
        assert [s.start_date for s in calendar] == [date(2026, 7, 25), date(2026, 8, 1)]
        assert calendar[-1].end_date == date(2026, 9, 1)
        assert [s.season_id for s in calendar] == [6, 7]

    def test_rejects_a_final_week_that_ends_on_the_first(self) -> None:
        hours = [[15.0, 64.0, 89.0]] * 2  # 18/07 and 25/07 → 01/08
        with pytest.raises(ValueError, match="closes a calendar month"):
            build_operative_calendar(date(2026, 7, 18), hours)

    def test_year_wrap_december_deck(self) -> None:
        # A December rv0: first week 28/11→05/12 (Friday 04/12 ⇒ December),
        # five weekly stages then January aggregated.
        # 02/01→01/02 is 30 days = 720 h.
        hours = [[40.0, 48.0, 80.0]] * 5 + [[168.0, 200.0, 352.0]]
        calendar = build_operative_calendar(date(2026, 11, 28), hours)
        assert calendar[-1].start_date == date(2027, 1, 2)
        assert calendar[-1].end_date == date(2027, 2, 1)
        assert [s.season_id for s in calendar] == [11, 11, 11, 11, 11, 0]
        assert [s.operative_year for s in calendar] == [2026] * 5 + [2027]

    def test_january_deck_first_week_belongs_to_the_new_year(self) -> None:
        # A January rv0: first week 27/12/2025→03/01/2026, six weekly stages
        # then February aggregated (07/02→01/03 is 22 days = 528 h).
        calendar = build_operative_calendar(
            date(2025, 12, 27), [[168.0]] * 6 + [[528.0]]
        )
        assert [s.season_id for s in calendar] == [0] * 6 + [1]
        assert [s.operative_year for s in calendar] == [2026] * 7

    def test_rejects_non_saturday_start(self) -> None:
        with pytest.raises(ValueError, match="Saturday"):
            build_operative_calendar(date(2024, 9, 1), _RV0_HOURS)

    def test_rejects_non_weekly_stage(self) -> None:
        hours = [[40.0, 48.0, 56.0]] + [_RV0_WEEK] * 4 + [_RV0_MONTH]
        with pytest.raises(ValueError, match="168"):
            build_operative_calendar(date(2024, 8, 31), hours)

    @pytest.mark.parametrize("week_hours", [167.0, 169.0])
    def test_rejects_summer_time_week(self, week_hours: float) -> None:
        hours = [_RV0_WEEK] * 2 + [[40.0, 48.0, week_hours - 88.0]]
        hours += [_RV0_WEEK] * 2 + [_RV0_MONTH]
        with pytest.raises(
            UnsupportedSourceError, match=f"stage 3 .*{week_hours:g} h in DP"
        ) as raised:
            build_operative_calendar(date(2024, 8, 31), hours)
        assert (raised.value.path, raised.value.field) == ("dadger.rvN", "DP duracao")

    def test_rejects_fractional_days(self) -> None:
        hours = [_RV0_WEEK] * 5 + [[150.0, 184.0, 312.0]]
        with pytest.raises(ValueError, match="whole"):
            build_operative_calendar(date(2024, 8, 31), hours)

    def test_rejects_final_stage_not_month_end(self) -> None:
        hours = [_RV0_WEEK] * 5 + [[152.0, 184.0, 288.0]]  # 624 h → 31/10
        with pytest.raises(ValueError, match="closes a calendar month"):
            build_operative_calendar(date(2024, 8, 31), hours)

    def test_multi_month_deterministic_trunk(self) -> None:
        # Three operative months: 3 weekly weeks (March) + the April monthly
        # trunk stage (04/04 → 01/05, 648 h) + the May terminal stage
        # (01/05 → 01/06, 744 h). Weekly stages carry March; each monthly
        # stage carries its own month.
        hours = (
            [[24.0, 64.0, 80.0]] * 3 + [[216.0, 216.0, 216.0]] + [[248.0, 248.0, 248.0]]
        )
        calendar = build_operative_calendar(date(2026, 3, 14), hours)
        assert [s.start_date for s in calendar] == [
            date(2026, 3, 14),
            date(2026, 3, 21),
            date(2026, 3, 28),
            date(2026, 4, 4),
            date(2026, 5, 1),
        ]
        assert calendar[-1].end_date == date(2026, 6, 1)
        assert [s.season_id for s in calendar] == [2, 2, 2, 3, 4]
        assert [s.total_hours for s in calendar] == [168.0, 168.0, 168.0, 648.0, 744.0]

    def test_rejects_final_stage_spanning_two_months(self) -> None:
        # A single final stage from 04/04 to 01/06 spans two civil months
        # (Apr+May): the terminal fan aggregates one month, so this is
        # rejected, not merged.
        hours = [[24.0, 64.0, 80.0]] * 3 + [[400.0, 500.0, 492.0]]  # 1392 h → 01/06
        with pytest.raises(ValueError, match="closes a calendar month"):
            build_operative_calendar(date(2026, 3, 14), hours)

    def test_rejects_too_many_weekly_stages(self) -> None:
        # Only the first month is weekly, at most six weeks. Eight weekly
        # stages is not a DECOMP shape.
        hours = [[168.0]] * 8 + [[552.0]]  # 8 weeks → 09/05, then 23 days → 01/06
        with pytest.raises(ValueError, match="at most"):
            build_operative_calendar(date(2026, 3, 14), hours)

    def test_monthly_only_calendar_starts_on_day_one(self) -> None:
        # No operative weeks: a Thursday 01/01 start, January as a monthly
        # trunk stage and February as the terminal stage.
        hours = [[126.0, 322.0, 296.0], [114.0, 291.0, 267.0]]
        calendar = build_operative_calendar(date(2026, 1, 1), hours)
        assert [s.start_date for s in calendar] == [date(2026, 1, 1), date(2026, 2, 1)]
        assert calendar[-1].end_date == date(2026, 3, 1)
        assert [s.season_id for s in calendar] == [0, 1]

    def test_rejects_monthly_first_stage_off_day_one(self) -> None:
        hours = [[408.0], [672.0]]  # 15/01 → 01/02, then February
        with pytest.raises(ValueError, match="first of a month"):
            build_operative_calendar(date(2026, 1, 15), hours)

    def test_rejects_single_stage(self) -> None:
        with pytest.raises(ValueError, match="two stages"):
            build_operative_calendar(date(2024, 8, 31), [_RV0_WEEK])


class TestStageRecords:
    def _calendar(self) -> list[OperativeStage]:
        return build_operative_calendar(date(2024, 8, 31), _RV0_HOURS)

    def test_record_shape(self) -> None:
        records = stage_records(self._calendar())
        assert [r["id"] for r in records] == list(range(6))
        first = records[0]
        assert first["start_date"] == "2024-08-31"
        assert first["season_id"] == 8
        assert first["blocks"] == [
            {"id": 0, "name": "HEAVY", "hours": 40.0},
            {"id": 1, "name": "MEDIUM", "hours": 48.0},
            {"id": 2, "name": "LIGHT", "hours": 80.0},
        ]
        assert first["risk_measure"] == "expectation"
        assert first["state_variables"] == {"storage": True, "inflow_lags": False}

    def test_no_num_openings_on_external_stages(self) -> None:
        """Every DECOMP stage is external-only, so novomodelo rejects a per-stage
        ``num_openings`` (and refuses ``num_scenarios`` as an unknown field); the
        node graph's per-node ``scenario_id`` binds the openings instead."""
        for record in stage_records(self._calendar()):
            assert "num_openings" not in record
            assert "num_scenarios" not in record

    def test_stage_records_inflow_lags_false(self) -> None:
        """Locks the lag-blind convention on EVERY stage, not
        just the first: ``inflow_lags`` disabled, ``storage`` enabled. This is
        the exact shape that trips novomodelo's non-fatal external-solver-interop
        validation warning on purpose — ``convert decomp --validate``
        whitelists that warning by relying on this convention holding.
        """
        records = stage_records(self._calendar())
        assert len(records) == 6
        for record in records:
            assert record["state_variables"]["inflow_lags"] is False
            assert record["state_variables"]["storage"] is True

    def test_convert_stages_document(self) -> None:
        case = make_decomp_case(Path("unused"), calendar=self._calendar())
        doc = convert_stages(
            case,
            annual_discount_rate=0.12,
            fan_probabilities=[0.5, 0.5],
        )
        assert doc["season_definitions"]["cycle_type"] == "monthly"
        assert len(doc["season_definitions"]["seasons"]) == 12
        graph = doc["policy_graph"]
        assert graph["type"] == "finite_horizon"
        assert graph["annual_discount_rate"] == 0.12
        # 6 stages: 5 trunk nodes (0..4) + a 2-node terminal fan (ids 5, 6).
        assert [n["id"] for n in graph["nodes"]] == [0, 1, 2, 3, 4, 5, 6]
        assert graph["nodes"][0] == {
            "id": 0,
            "stage_id": 0,
            "scenario_id": 0,
            "label": "trunk-0",
        }
        assert graph["nodes"][-1] == {
            "id": 6,
            "stage_id": 5,
            "scenario_id": 1,
            "label": "fan-1",
        }
        # 4 trunk edges (0->1..3->4) + 2 terminal branch edges (4->5, 4->6).
        assert len(graph["transitions"]) == 6
        assert graph["transitions"][0] == {
            "source_id": 0,
            "target_id": 1,
            "probability": 1.0,
        }
        assert graph["transitions"][-2:] == [
            {"source_id": 4, "target_id": 5, "probability": 0.5},
            {"source_id": 4, "target_id": 6, "probability": 0.5},
        ]
        assert "pre_study_stages" not in doc


class TestBuildNodeGraph:
    def test_trunk_plus_fan_ids_and_stages(self) -> None:
        # 4 stages: trunk stages 0,1,2 then a 3-opening terminal fan at stage 3.
        nodes, transitions = build_node_graph(4, [0.2, 0.3, 0.5])
        assert nodes == [
            {"id": 0, "stage_id": 0, "scenario_id": 0, "label": "trunk-0"},
            {"id": 1, "stage_id": 1, "scenario_id": 0, "label": "trunk-1"},
            {"id": 2, "stage_id": 2, "scenario_id": 0, "label": "trunk-2"},
            {"id": 3, "stage_id": 3, "scenario_id": 0, "label": "fan-0"},
            {"id": 4, "stage_id": 3, "scenario_id": 1, "label": "fan-1"},
            {"id": 5, "stage_id": 3, "scenario_id": 2, "label": "fan-2"},
        ]
        assert transitions == [
            {"source_id": 0, "target_id": 1, "probability": 1.0},
            {"source_id": 1, "target_id": 2, "probability": 1.0},
            {"source_id": 2, "target_id": 3, "probability": 0.2},
            {"source_id": 2, "target_id": 4, "probability": 0.3},
            {"source_id": 2, "target_id": 5, "probability": 0.5},
        ]

    def test_single_root_at_stage_zero(self) -> None:
        """Exactly one node sits at stage 0 (the trunk head / graph root)."""
        nodes, _ = build_node_graph(4, [0.5, 0.5])
        assert sum(1 for n in nodes if n["stage_id"] == 0) == 1

    def test_leaves_only_at_terminal_stage(self) -> None:
        """Every node with no out-edge sits at the final stage (no mid-horizon
        leaf), and every edge advances exactly one stage."""
        nodes, transitions = build_node_graph(4, [0.5, 0.5])
        terminal_stage = max(n["stage_id"] for n in nodes)
        stage_of = {n["id"]: n["stage_id"] for n in nodes}
        sources = {t["source_id"] for t in transitions}
        for node in nodes:
            if node["id"] not in sources:
                assert node["stage_id"] == terminal_stage
        for t in transitions:
            assert stage_of[t["target_id"]] == stage_of[t["source_id"]] + 1

    def test_degenerate_single_scenario_fan(self) -> None:
        """A one-member fan degenerates to a pure chain into one terminal leaf."""
        nodes, transitions = build_node_graph(3, [1.0])
        assert [n["id"] for n in nodes] == [0, 1, 2]
        assert transitions[-1] == {"source_id": 1, "target_id": 2, "probability": 1.0}

    def test_rejects_single_stage(self) -> None:
        with pytest.raises(ValueError, match="trunk stage and a terminal"):
            build_node_graph(1, [0.5, 0.5])


class TestFromDadger:
    def test_rejects_cross_subsystem_mismatch(self) -> None:
        import pandas as pd

        class _Dt:
            dia, mes, ano = 31, 8, 2024

        class _Dadger:
            dt = _Dt()

            @staticmethod
            def dp(df: bool = False) -> pd.DataFrame:
                rows = []
                for estagio in (1, 2):
                    for sbm, d1 in ((1, 40.0), (2, 40.0 if estagio == 1 else 48.0)):
                        rows.append(
                            {
                                "codigo_submercado": sbm,
                                "estagio": estagio,
                                "numero_patamares": 3,
                                "duracao_1": d1,
                                "duracao_2": 48.0,
                                "duracao_3": 80.0,
                            }
                        )
                return pd.DataFrame(rows)

        with pytest.raises(ValueError, match="differ across"):
            operative_calendar_from_dadger(_Dadger())

    def test_a_blank_dp_duration_is_refused_naming_the_record(
        self, tmp_path: Path
    ) -> None:
        stub = _dp_stub(tmp_path, _DP_SE_BLANK_DURATION_2)
        with pytest.raises(FieldParseError) as raised:
            operative_calendar_from_dadger(stub)
        assert (raised.value.path, raised.value.field) == ("dadger.rvN", "DP duracao")
        assert "subsystem 1 at stage 1 without the duration of patamar 2" in str(
            raised.value
        )

    def test_a_dp_duration_no_record_gives_is_refused_naming_the_record(
        self, tmp_path: Path
    ) -> None:
        stub = _dp_stub(tmp_path, _DP_SE_NO_DURATION_3)
        with pytest.raises(FieldParseError) as raised:
            operative_calendar_from_dadger(stub)
        assert (raised.value.path, raised.value.field) == ("dadger.rvN", "DP duracao")
        assert "subsystem 1 at stage 1 without the duration of patamar 3" in str(
            raised.value
        )

    def test_a_blank_dp_duration_is_not_reported_as_a_subsystem_mismatch(
        self, tmp_path: Path
    ) -> None:
        stub = _dp_stub(tmp_path, _DP_SE, _DP_S_BLANK_DURATION_2)
        with pytest.raises(FieldParseError, match="subsystem 2 at stage 1 without"):
            operative_calendar_from_dadger(stub)


class TestCVaRRiskMeasure:
    """CVaR resolution + emission: the deck's ``AR`` register (or, for a blank
    NEWAVE-inherited ``AR``, the FCF header ``cortesh.dat``) maps to novomodelo's
    per-stage ``risk_measure`` and drives the stopping-rule switch."""

    def _calendar(self) -> list[OperativeStage]:
        return build_operative_calendar(date(2024, 8, 31), _RV0_HOURS)

    @staticmethod
    def _dadger_with_ar(ar: object | None) -> MagicMock:
        d = MagicMock()
        d.data.of_type.return_value = [] if ar is None else [ar]
        return d

    def test_stage_records_applies_cvar_uniformly(self) -> None:
        # Emitted on EVERY stage (uniform), regardless of the AR starting
        # period: CVaR collapses to expectation on the deterministic trunk, and
        # novomodelo's gap rule under CVaR+enumerated requires a uniform measure.
        cvar = CVaRConfig(from_stage_index=5, alpha=0.15, lambda_=0.4)
        records = stage_records(self._calendar(), cvar)
        assert all(
            r["risk_measure"] == {"cvar": {"alpha": 0.15, "lambda": 0.4}}
            for r in records
        )

    def test_stage_records_none_is_all_expectation(self) -> None:
        records = stage_records(self._calendar(), None)
        assert all(r["risk_measure"] == "expectation" for r in records)

    def test_no_ar_register_is_expectation(self) -> None:
        assert resolve_cvar(self._dadger_with_ar(None), None) is None

    def test_explicit_ar_percent_maps_to_fraction(self) -> None:
        ar = SimpleNamespace(estagio=1, lamb=40.0, alfa=15.0)
        assert resolve_cvar(self._dadger_with_ar(ar), None) == CVaRConfig(
            from_stage_index=0, alpha=0.15, lambda_=0.4
        )

    def test_explicit_ar_already_fraction_not_divided(self) -> None:
        ar = SimpleNamespace(estagio=1, lamb=0.4, alfa=0.15)
        assert resolve_cvar(self._dadger_with_ar(ar), None) == CVaRConfig(
            from_stage_index=0, alpha=0.15, lambda_=0.4
        )

    def test_ar_starting_period_offsets_stage_index(self) -> None:
        ar = SimpleNamespace(estagio=4, lamb=40.0, alfa=15.0)
        cvar = resolve_cvar(self._dadger_with_ar(ar), None)
        assert cvar is not None and cvar.from_stage_index == 3

    def test_blank_ar_falls_back_to_cortesh(self) -> None:
        ar = SimpleNamespace(estagio=1, lamb=None, alfa=None)
        with patch(
            "novomodelo_bridge.decomp.temporal._cortesh_cvar", return_value=(0.15, 0.4)
        ):
            cvar = resolve_cvar(self._dadger_with_ar(ar), Path("cortesh.dat"))
        assert cvar == CVaRConfig(from_stage_index=0, alpha=0.15, lambda_=0.4)

    def test_blank_ar_with_a_foreign_cortesh_names_the_file(
        self, tmp_path: Path
    ) -> None:
        cortesh = tmp_path / "cortesh.dat"
        cortesh.write_bytes(b"not a NEWAVE cut header\n")
        ar = SimpleNamespace(estagio=1, lamb=None, alfa=None)

        with pytest.raises(FieldParseError) as refused:
            resolve_cvar(self._dadger_with_ar(ar), cortesh)

        assert refused.value.path == str(cortesh)

    def test_blank_ar_without_cortesh_is_expectation(self) -> None:
        ar = SimpleNamespace(estagio=1, lamb=None, alfa=None)
        assert resolve_cvar(self._dadger_with_ar(ar), None) is None

    def test_zero_lambda_is_expectation(self) -> None:
        ar = SimpleNamespace(estagio=1, lamb=0.0, alfa=0.15)
        assert resolve_cvar(self._dadger_with_ar(ar), None) is None


class TestConvertConfigStoppingRules:
    """``convert_config`` emits the deck's GP as a relative gap stopping rule
    (with the NI iteration backstop) unconditionally — the faithful analogue of
    DECOMP's ``100 * (Zsup/Zinf - 1) <= GP`` convergence, ``GP`` in percent. It
    is admissible under CVaR too: novomodelo computes the exact risk-adjusted
    upper bound under enumerated forwards, and ``stage_records`` emits CVaR
    uniformly so the measure is stage-uniform."""

    @staticmethod
    def _dadger() -> MagicMock:
        d = MagicMock()
        d.ni.iteracoes = 500
        d.gp.data = [0.001]
        return d

    def test_emits_gap_plus_iteration_rules(self) -> None:
        case = make_decomp_case(Path("unused"), dadger=self._dadger())
        cfg = convert_config(case)
        rules = cfg["training"]["stopping_rules"]
        assert [r["type"] for r in rules] == ["gap", "iteration_limit"]
        assert rules[0]["relative_tolerance"] == 0.001
        assert rules[1]["limit"] == 500


def test_convert_config_pins_penalty_inflow_non_negativity() -> None:
    """The method is emitted, not left to novomodelo's default, and is the
    unbounded ``penalty`` correction."""
    dadger = MagicMock()
    dadger.ni.iteracoes = 500
    dadger.gp.data = [0.001]
    cfg = convert_config(make_decomp_case(Path("unused"), dadger=dadger))
    assert cfg["modeling"]["inflow_non_negativity"] == {"method": "penalty"}


def test_convert_penalties_ncs_curtailment_is_free() -> None:
    penalties = convert_penalties(deficit_cost=1000.0, rho_max=1.0)
    assert penalties["non_controllable_source"] == {"curtailment_cost": 0.0}
