"""Tier-1 tests for the special-constraint register readers.

Synthetic-fixture only — a fake ``Dadger`` returns pandas DataFrames shaped like
``idecomp``'s ``df=True`` accessors, so these run in CI with no real deck.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.errors import FieldParseError
from novomodelo_bridge.decomp.constraint_registers import (
    BoundConflict,
    ConstraintCensus,
    ConstraintRecord,
    ConstraintTerm,
    StageBounds,
    bound_conflicts_diagnostic,
    detect_libs_electrical,
    detect_unconverted_rha,
    drop_unknown_entities,
    lowers_to_bound,
    read_constraints,
    screen_constraints,
)
from novomodelo_bridge.decomp.converters.cadastro import EffectiveCadastro
from novomodelo_bridge.decomp.converters.constraints import (
    emit_re_generics,
    emit_rhq_rhv_generics,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import OperativeStage
from tests.conftest import _FakeDadger, make_decomp_case


def _stage(index: int, n_blocks: int) -> OperativeStage:
    return OperativeStage(
        index=index,
        start_date=date(2026, 7, 4),
        end_date=date(2026, 7, 11),
        season_id=6,
        block_hours=tuple(168.0 / n_blocks for _ in range(n_blocks)),
    )


def _decl(*rows: tuple[int, int, int]) -> pd.DataFrame:
    """RE/HQ/HV declaration rows: (constraint_id, estagio_inicial, estagio_final)."""
    return pd.DataFrame(
        rows, columns=["codigo_restricao", "estagio_inicial", "estagio_final"]
    )


def _coeff(*rows: tuple, tipo: bool = False, freq: bool = False) -> pd.DataFrame:
    """FU/CQ/CV rows: (constraint_id, codigo_usina, coeficiente, estagio[, tipo|freq])."""
    cols = ["codigo_restricao", "codigo_usina", "coeficiente", "estagio"]
    if tipo:
        cols.append("tipo")
    if freq:
        cols.append("frequencia")
    return pd.DataFrame(rows, columns=cols)


def _ft(*rows: tuple) -> pd.DataFrame:
    """FT rows: (constraint_id, codigo_submercado, codigo_usina, coeficiente, estagio)."""
    return pd.DataFrame(
        rows,
        columns=[
            "codigo_restricao",
            "codigo_submercado",
            "codigo_usina",
            "coeficiente",
            "estagio",
        ],
    )


def _fi(*rows: tuple) -> pd.DataFrame:
    """FI rows: (cid, codigo_submercado_de, codigo_submercado_para, coeficiente, estagio)."""
    return pd.DataFrame(
        rows,
        columns=[
            "codigo_restricao",
            "codigo_submercado_de",
            "codigo_submercado_para",
            "coeficiente",
            "estagio",
        ],
    )


def _fe(*rows: tuple) -> pd.DataFrame:
    """FE rows: (cid, estagio, numero_contrato, codigo_submercado, coeficiente)."""
    return pd.DataFrame(
        rows,
        columns=[
            "codigo_restricao",
            "estagio",
            "numero_contrato",
            "codigo_submercado",
            "coeficiente",
        ],
    )


def _lu(*rows: tuple) -> pd.DataFrame:
    """Per-block limit rows: (cid, estagio, li1, ls1, li2, ls2, li3, ls3)."""
    return pd.DataFrame(
        rows,
        columns=[
            "codigo_restricao",
            "estagio",
            "limite_inferior_1",
            "limite_superior_1",
            "limite_inferior_2",
            "limite_superior_2",
            "limite_inferior_3",
            "limite_superior_3",
        ],
    )


def _lv(*rows: tuple) -> pd.DataFrame:
    """Stage-level limit rows: (cid, estagio, limite_inferior, limite_superior)."""
    return pd.DataFrame(
        rows,
        columns=["codigo_restricao", "estagio", "limite_inferior", "limite_superior"],
    )


def _he(*rows: tuple) -> pd.DataFrame:
    """HE rows, all 9 idecomp columns: (cid, estagio, limite, tipo_limite,
    forma_calculo_produtibilidades, tipo_valores_produtibilidades,
    arquivo_produtibilidades, valor_penalidade, tipo_penalidade)."""
    return pd.DataFrame(
        rows,
        columns=[
            "codigo_restricao",
            "estagio",
            "limite",
            "tipo_limite",
            "forma_calculo_produtibilidades",
            "tipo_valores_produtibilidades",
            "arquivo_produtibilidades",
            "valor_penalidade",
            "tipo_penalidade",
        ],
    )


def _cm(*rows: tuple) -> pd.DataFrame:
    """CM rows: (constraint_id, codigo_ree, coeficiente)."""
    return pd.DataFrame(rows, columns=["codigo_restricao", "codigo_ree", "coeficiente"])


def _only(census_records: Iterable[ConstraintRecord], cid: int) -> ConstraintRecord:
    records = [r for r in census_records if r.constraint_id == cid]
    assert len(records) == 1, f"expected exactly one record for {cid}"
    return records[0]


def _term(coefficient: float, variable: str = "QDEF") -> ConstraintTerm:
    """A single flow term on one plant, for classifier-only tests."""
    return ConstraintTerm(code=30, coefficient=coefficient, variable=variable)


def _single_term_record(coefficient: float, variable: str = "QDEF") -> ConstraintRecord:
    """A minimal single-term HQ record built directly, no ``Dadger`` fixture —
    only ``lowers_to_bound``'s classification is under test."""
    return ConstraintRecord(
        family="HQ",
        constraint_id=1,
        stage_start=0,
        stage_end=0,
        terms=(_term(coefficient, variable),),
        bounds={},
        per_block=True,
    )


def test_re_single_term_lowers_to_generation_bound() -> None:
    dadger = _FakeDadger(
        re=_decl((10, 1, 2)),
        fu=_coeff((10, 21, 1.0, 1, float("nan")), freq=True),
        lu=_lu((10, 1, 50.0, 212.0, 50.0, 212.0, 50.0, 212.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 10)
    assert rec.is_single_term
    assert rec.terms[0].variable == "generation"
    assert lowers_to_bound(rec)
    assert rec in census.to_bounds


def test_re_multi_term_lowers_to_generic() -> None:
    dadger = _FakeDadger(
        re=_decl((401, 1, 3)),
        fu=_coeff(
            (401, 285, 1.0, 1, float("nan")),
            (401, 287, 1.0, 1, float("nan")),
            freq=True,
        ),
        lu=_lu((401, 1, 0.0, 500.0, 0.0, 500.0, 0.0, 500.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 401)
    assert not rec.is_single_term
    assert not lowers_to_bound(rec)
    assert rec in census.to_generic


def test_re_thermal_only_read() -> None:
    """FT-only participation (no FU) still produces a term, not skipped_no_terms."""
    dadger = _FakeDadger(
        re=_decl((10, 1, 2)),
        ft=_ft((10, 1, 5, 1.0, 1)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 10)
    assert len(rec.terms) == 1
    assert rec.terms[0].variable == "thermal_generation"
    assert rec.terms[0].submarket == 1


def test_re_thermal_only_single_term_lowers_to_generation_bound() -> None:
    """A single-term ``FT`` RE (no ``FU``/``FI``) lowers to a thermal
    ``generation`` bound: the record moves into ``to_bounds`` and out of
    ``to_generic``."""
    dadger = _FakeDadger(
        re=_decl((10, 1, 2)),
        ft=_ft((10, 1, 5, 1.0, 1)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 10)
    assert rec.terms[0].variable == "thermal_generation"
    assert lowers_to_bound(rec)
    assert rec in census.to_bounds
    assert rec not in census.to_generic


def test_re_thermal_only_no_double_emission() -> None:
    """The same FT-only census never reaches ``emit_re_generics``: the reader
    moves it to ``to_bounds``, so the generic emitter's ``to_generic`` filter
    does not see it and it emits nothing (no special-casing in
    ``constraints.py`` — the reader's split is the whole mechanism)."""
    dadger = _FakeDadger(
        re=_decl((10, 1, 2)),
        ft=_ft((10, 1, 5, 1.0, 1)),
    )
    census = read_constraints(dadger)
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), thermal_codes=(5,))
    calendar = [_stage(0, 1), _stage(1, 1)]

    case = make_decomp_case(Path("unused"), calendar=calendar)
    result = emit_re_generics(
        case, id_map, census=census, line_map={}, contract_tokens={}, big_m=0.0
    )

    assert result is None


def test_re_interchange_only_is_generic() -> None:
    """FI-only participation (no FU) reads an interchange term and stays generic."""
    dadger = _FakeDadger(
        re=_decl((11, 1, 1)),
        fi=_fi((11, "SE", "S", 1.0, 1)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 11)
    assert len(rec.terms) == 1
    term = rec.terms[0]
    assert term.variable == "interchange"
    assert term.submarket_de == "SE"
    assert term.submarket_para == "S"
    assert rec in census.to_generic


def test_re_all_four_registers() -> None:
    """FU + FT + FI + FE on the same RE merge into four distinct terms."""
    dadger = _FakeDadger(
        re=_decl((12, 1, 1)),
        fu=_coeff((12, 21, 1.0, 1, float("nan")), freq=True),
        ft=_ft((12, 1, 5, 1.0, 1)),
        fi=_fi((12, "SE", "S", 1.0, 1)),
        fe=_fe((12, 1, 3, 2, 1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 12)
    assert len(rec.terms) == 4
    assert {t.variable for t in rec.terms} == {
        "generation",
        "thermal_generation",
        "interchange",
        "contract",
    }


def test_re_fe_reads_a_contract_term_with_its_stage_schedule() -> None:
    """An ``FE`` line names the contract by number and submarket, and a later
    ``FE`` line for the same contract changes its coefficient from that stage."""
    dadger = _FakeDadger(
        re=_decl((13, 1, 3)),
        fe=_fe((13, 1, 3, 2, 1.0), (13, 2, 3, 2, -1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 13)
    (term,) = rec.terms
    assert (term.variable, term.code, term.submarket) == ("contract", 3, 2)
    assert [term.coefficient_at(stage) for stage in range(3)] == [1.0, -1.0, -1.0]
    assert rec in census.to_generic


def test_hq_qdef_single_lowers_to_outflow_bound() -> None:
    dadger = _FakeDadger(
        hq=_decl((5, 1, 1)),
        cq=_coeff((5, 30, 1.0, 1, "QDEF"), tipo=True),
        lq=_lu((5, 1, 10.0, 100.0, 10.0, 100.0, 10.0, 100.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 5)
    assert rec.terms[0].variable == "QDEF"
    assert lowers_to_bound(rec)


def test_hq_qbom_single_lowers_to_pumping_bound() -> None:
    """A single-term ``QBOM`` RHQ lowers to a pumping ``flow`` bound: the
    record moves into ``to_bounds`` and out of ``to_generic``."""
    dadger = _FakeDadger(
        hq=_decl((5, 1, 1)),
        cq=_coeff((5, 30, 1.0, 1, "QBOM"), tipo=True),
        lq=_lu((5, 1, 5.0, 80.0, 5.0, 80.0, 5.0, 80.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 5)
    assert rec.terms[0].variable == "QBOM"
    assert lowers_to_bound(rec) is True
    assert rec in census.to_bounds
    assert rec not in census.to_generic


def test_hq_qbom_no_double_emission() -> None:
    """The same QBOM-only census never reaches ``emit_rhq_rhv_generics``: the
    reader moves it to ``to_bounds``, so the generic emitter's ``to_generic``
    filter (``family in ("HQ", "HV")``) does not see it and it returns ``None``
    (no special-casing in ``constraints.py`` — the reader's split is the whole
    mechanism)."""
    dadger = _FakeDadger(
        hq=_decl((5, 1, 1)),
        cq=_coeff((5, 30, 1.0, 1, "QBOM"), tipo=True),
        lq=_lu((5, 1, 5.0, 80.0, 5.0, 80.0, 5.0, 80.0)),
    )
    census = read_constraints(dadger)
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",))
    df = pd.DataFrame({5: {}}).T
    df.index.name = "codigo_usina"
    effective = EffectiveCadastro(base=df, n_stages=1, stage_varying={})
    calendar = [_stage(0, 1)]

    case = make_decomp_case(Path("unused"), calendar=calendar)
    result = emit_rhq_rhv_generics(
        case,
        id_map,
        census=census,
        pumping_station_ids={},
        effective=effective,
        flow_penalty=0.0,
        volume_penalty=0.0,
    )

    assert result is None


def test_hq_qdes_single_lowers_to_diversion_bound() -> None:
    """A single-term ``QDES`` RHQ lowers to a two-sided hydro ``diversion``
    bound, now that novomodelo's
    generic-constraint-authoring landed ``min_diversion_m3s``."""
    dadger = _FakeDadger(
        hq=_decl((6, 1, 1)),
        cq=_coeff((6, 31, 1.0, 1, "QDES"), tipo=True),
        lq=_lu((6, 1, 0.0, 50.0, 0.0, 50.0, 0.0, 50.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 6)
    assert rec.is_single_term
    assert rec.terms[0].variable == "QDES"
    assert lowers_to_bound(rec)
    assert rec in census.to_bounds
    assert rec not in census.to_generic


def test_hq_qver_single_lowers_to_spillage_bound() -> None:
    """A single-term ``QVER`` RHQ lowers to a two-sided hydro ``spillage``
    bound, now that novomodelo's
    generic-constraint-authoring landed ``min/max_spillage_m3s``."""
    dadger = _FakeDadger(
        hq=_decl((9, 1, 1)),
        cq=_coeff((9, 31, 1.0, 1, "QVER"), tipo=True),
        lq=_lu((9, 1, 0.0, 50.0, 0.0, 50.0, 0.0, 50.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 9)
    assert rec.is_single_term
    assert rec.terms[0].variable == "QVER"
    assert lowers_to_bound(rec)
    assert rec in census.to_bounds
    assert rec not in census.to_generic


def test_hq_mixed_flow_variables_one_plant_is_multi_term_generic() -> None:
    """QDEF + QDES on the same plant is two terms -> a generic constraint."""
    dadger = _FakeDadger(
        hq=_decl((164, 1, 1)),
        cq=_coeff(
            (164, 182, 1.0, 1, "QDEF"),
            (164, 182, 1.0, 1, "QDES"),
            tipo=True,
        ),
        lq=_lu((164, 1, 0.0, 900.0, 0.0, 900.0, 0.0, 900.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 164)
    assert rec.is_single_entity  # one plant …
    assert not rec.is_single_term  # … but two variables
    assert not lowers_to_bound(rec)


def test_non_unit_single_term_is_generic() -> None:
    """A single QDEF term with a non-unit coefficient (``0.5·QDEF ≤ U`` means
    ``QDEF ≤ 2U``) must not lower to a face-value bound — it routes to the
    generic emitter, which honours the coefficient."""
    record = _single_term_record(0.5)
    assert not lowers_to_bound(record)


def test_unit_negative_single_term_lowers_to_bound() -> None:
    """``|coef| == 1`` still lowers to a bound when the sign is negative."""
    record = _single_term_record(-1.0)
    assert lowers_to_bound(record)


def test_non_unit_single_term_qdes_is_generic() -> None:
    """A non-unit ``QDES`` coefficient stays generic too — the coefficient
    check applies uniformly across the whole ``_BOUNDS_AXIS`` membership,
    diversion included."""
    record = _single_term_record(0.5, variable="QDES")
    assert not lowers_to_bound(record)


def test_non_unit_single_term_qver_is_generic() -> None:
    """Same as above for ``QVER`` — the coefficient check is variable-agnostic."""
    record = _single_term_record(0.5, variable="QVER")
    assert not lowers_to_bound(record)


def test_hv_varm_single_lowers_to_storage_bound() -> None:
    dadger = _FakeDadger(
        hv=_decl((7, 1, 2)),
        cv=_coeff((7, 40, 1.0, 1, "VARM"), tipo=True),
        lv=_lv((7, 1, 100.0, 900.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HV"], 7)
    assert not rec.per_block
    assert rec.terms[0].variable == "VARM"
    assert lowers_to_bound(rec)
    # Stage-level bounds carry a single slot.
    assert rec.bounds[0].lower == (100.0,)
    assert rec.bounds[0].upper == (900.0,)


def test_he_percentage_is_lower_bound() -> None:
    """``tipo_limite = 2`` (percentage of the REE's max stored energy) is a lower
    limit — the unit flag never selects which side the limit lands on."""
    dadger = _FakeDadger(
        he=_he((7, 1, 20.0, 2, 0, 1, "PRODRHE.DAT", 3370.0, 1)),
        cm=_cm((7, 3, 1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HE"], 7)
    assert rec.bounds[0].lower == (20.0,)
    assert rec.bounds[0].upper == (None,)


def test_he_absolute_is_lower_bound() -> None:
    """``tipo_limite = 1`` (absolute MWmes) lands on the same lower side as
    ``tipo_limite = 2`` — same side, different unit."""
    dadger = _FakeDadger(
        he=_he((7, 1, 500.0, 1, 0, 1, "PRODRHE.DAT", 3370.0, 1)),
        cm=_cm((7, 3, 1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HE"], 7)
    assert rec.bounds[0].lower == (500.0,)
    assert rec.bounds[0].upper == (None,)


def test_he_metadata_captured() -> None:
    dadger = _FakeDadger(
        he=_he((7, 1, 20.0, 2, 0, 1, "PRODRHE.DAT", 1234.5, 1)),
        cm=_cm((7, 3, 1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HE"], 7)
    assert rec.he_meta is not None
    assert rec.he_meta.forma_calculo_produtibilidades == 0
    assert rec.he_meta.arquivo_produtibilidades == "PRODRHE.DAT"
    assert rec.he_meta.valor_penalidade == 1234.5
    assert rec.he_meta.tipo_penalidade == 1


def test_he_violation_flag_blank_and_zero_agree_across_stages() -> None:
    dadger = _FakeDadger(
        he=_he(
            (7, 1, 20.0, 2, 0, 1, None, 3370.0, 0),
            (7, 2, 20.0, 2, 0, 1, None, 3370.0, None),
        ),
        cm=_cm((7, 3, 1.0)),
    )
    rec = _only(read_constraints(dadger).by_family["HE"], 7)
    assert rec.he_meta is not None
    assert rec.he_meta.violation_is_infeasible


def test_he_violation_flag_changing_between_stages_raises() -> None:
    dadger = _FakeDadger(
        he=_he(
            (7, 1, 20.0, 2, 0, 1, None, 3370.0, 0),
            (7, 2, 20.0, 2, 0, 1, None, 3370.0, 1),
        ),
        cm=_cm((7, 3, 1.0)),
    )
    with pytest.raises(FieldParseError, match="changes its violation flag"):
        read_constraints(dadger)


def test_he_violation_flag_outside_zero_one_raises() -> None:
    dadger = _FakeDadger(
        he=_he((7, 1, 20.0, 2, 0, 1, None, 3370.0, 2)),
        cm=_cm((7, 3, 1.0)),
    )
    with pytest.raises(FieldParseError, match="violation flag \\(field 9\\) 2"):
        read_constraints(dadger)


def test_he_is_generic() -> None:
    dadger = _FakeDadger(
        he=_he((7, 1, 20.0, 2, 0, 1, "PRODRHE.DAT", 3370.0, 1)),
        cm=_cm((7, 3, 1.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HE"], 7)
    assert rec.family == "HE"
    assert rec.per_block is False
    assert rec.terms[0].variable == "energy"
    assert rec.is_single_term  # one REE …
    assert not lowers_to_bound(rec)  # … but energy has no bounds axis
    assert rec in census.to_generic


def test_sparse_limits_forward_fill_over_stage_range() -> None:
    """A limit declared only at the first stage densifies over the whole range."""
    dadger = _FakeDadger(
        re=_decl((10, 1, 3)),
        fu=_coeff((10, 21, 1.0, 1, float("nan")), freq=True),
        lu=_lu((10, 1, 5.0, 9.0, 5.0, 9.0, 5.0, 9.0)),  # declared at stage 1 only
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 10)
    assert sorted(rec.bounds) == [0, 1, 2]  # dense over the 0-based range
    assert all(rec.bounds[s].lower[0] == 5.0 for s in (0, 1, 2))


def test_declared_constraint_without_participation_is_skipped() -> None:
    dadger = _FakeDadger(
        re=_decl((10, 1, 1), (11, 1, 1)),  # 11 has no FU rows
        fu=_coeff((10, 21, 1.0, 1, float("nan")), freq=True),
        lu=_lu((10, 1, 5.0, 9.0, 5.0, 9.0, 5.0, 9.0)),
    )
    census = read_constraints(dadger)
    assert {r.constraint_id for r in census.by_family["RE"]} == {10}


def test_per_block_bounds_read_all_declared_slots() -> None:
    dadger = _FakeDadger(
        hq=_decl((5, 1, 1)),
        cq=_coeff((5, 30, 1.0, 1, "QTUR"), tipo=True),
        lq=_lu((5, 1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 5)
    assert rec.per_block
    assert rec.bounds[0].lower == (1.0, 3.0, 5.0)
    assert rec.bounds[0].upper == (2.0, 4.0, 6.0)


def test_frequency_split_plant_contributes_two_terms() -> None:
    """A plant declared at 50 and 60 Hz is two terms -> generic, not one bound."""
    dadger = _FakeDadger(
        re=_decl((20, 1, 1)),
        fu=_coeff(
            (20, 66, 1.0, 1, 50.0),
            (20, 66, 1.0, 1, 60.0),
            freq=True,
        ),
        lu=_lu((20, 1, 0.0, 14000.0, 0.0, 14000.0, 0.0, 14000.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["RE"], 20)
    assert rec.is_single_entity  # one plant code …
    assert not rec.is_single_term  # … split across two frequencies
    assert {t.frequency for t in rec.terms} == {50.0, 60.0}
    assert not lowers_to_bound(rec)


def test_rha_registers_warn_naming_their_constraint_ids() -> None:
    """``HA``/``LA``/``CA`` rows warn that the RHA family is not converted,
    naming every constraint id the three registers declare."""
    dadger = _FakeDadger(
        ha=pd.DataFrame(
            [(1, 1, 2)],
            columns=["codigo_restricao", "estagio_inicial", "estagio_final"],
        ),
        la=pd.DataFrame(
            [(1, 1, 0.0, 500.0), (4, 1, 0.0, 100.0)],
            columns=[
                "codigo_restricao",
                "estagio",
                "limite_inferior",
                "limite_superior",
            ],
        ),
        ca=pd.DataFrame(
            [(1, 1, 6)], columns=["codigo_restricao", "estagio", "codigo_usina"]
        ),
    )

    diagnostic = detect_unconverted_rha(dadger)

    assert diagnostic is not None
    assert diagnostic.code == "decomp-rha-family-unconverted"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [[1], [4]]


def test_deck_without_rha_registers_has_no_rha_finding() -> None:
    assert detect_unconverted_rha(_FakeDadger(re=_decl((10, 1, 2)))) is None


def test_libs_electrical_warns_only_when_the_deck_declares_the_file(
    tmp_path: Path,
) -> None:
    diagnostic = detect_libs_electrical(
        tmp_path / "lib_restricao-eletrica-especial.csv"
    )
    assert diagnostic is not None
    assert diagnostic.severity is Severity.WARNING

    assert detect_libs_electrical(None) is None


def test_stage_varying_coefficient_reads_a_schedule() -> None:
    """A coefficient re-declared at a later stage holds from that stage on."""
    dadger = _FakeDadger(
        hv=_decl((108, 1, 3)),
        cv=_coeff((108, 24, 1.0, 1, "VARM"), (108, 24, 2.0, 3, "VARM"), tipo=True),
        lv=_lv((108, 1, 120.0, float("nan"))),
    )
    [term] = _only(read_constraints(dadger).by_family["HV"], 108).terms
    assert term.schedule == ((0, 1.0), (2, 2.0))
    assert [term.coefficient_at(s) for s in range(3)] == [1.0, 1.0, 2.0]


def test_term_declared_after_the_first_stage_is_absent_before_it() -> None:
    """A term joining at stage 2 contributes nothing at stage 1, as the source
    model reads it; the term declared from stage 1 stays a constant."""
    dadger = _FakeDadger(
        hq=_decl((119, 1, 3)),
        cq=_coeff((119, 275, 1.0, 1, "QTUR"), (119, 277, 1.0, 2, "QTUR"), tipo=True),
        lq=_lu((119, 1, float("nan"), 11000.0) + (float("nan"), 11000.0) * 2),
    )
    rec = _only(read_constraints(dadger).by_family["HQ"], 119)
    first, late = rec.terms
    assert first.schedule == ()
    assert late.schedule == ((1, 1.0),)
    assert [late.coefficient_at(s) for s in range(3)] == [0.0, 1.0, 1.0]
    assert not lowers_to_bound(rec)


def test_repeated_constant_coefficient_stays_constant() -> None:
    dadger = _FakeDadger(
        re=_decl((10, 1, 2)),
        fu=_coeff(
            (10, 21, 1.0, 1, float("nan")), (10, 21, 1.0, 2, float("nan")), freq=True
        ),
        lu=_lu((10, 1, 50.0, 212.0, 50.0, 212.0, 50.0, 212.0)),
    )
    rec = _only(read_constraints(dadger).by_family["RE"], 10)
    assert rec.terms[0].schedule == ()
    assert lowers_to_bound(rec)


def test_declaration_before_the_first_stage_holds_from_it() -> None:
    dadger = _FakeDadger(
        hv=_decl((7, 2, 3)),
        cv=_coeff((7, 24, 2.0, 1, "VARM"), tipo=True),
        lv=_lv((7, 2, 120.0, float("nan"))),
    )
    [term] = _only(read_constraints(dadger).by_family["HV"], 7).terms
    assert term.schedule == ()
    assert term.coefficient == 2.0


def test_single_term_with_a_non_unit_coefficient_at_a_later_stage_is_generic() -> None:
    dadger = _FakeDadger(
        hq=_decl((5, 1, 2)),
        cq=_coeff((5, 30, 1.0, 1, "QTUR"), (5, 30, 2.0, 2, "QTUR"), tipo=True),
        lq=_lu((5, 1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
    )
    census = read_constraints(dadger)
    rec = _only(census.by_family["HQ"], 5)
    assert not lowers_to_bound(rec)
    assert rec in census.to_generic


def test_constraint_without_a_term_at_its_first_stage_is_rejected() -> None:
    """The source model aborts on a constraint with no coefficient at its
    first stage; the reader fails loud on the same deck."""
    dadger = _FakeDadger(
        re=_decl((991, 1, 3)),
        fu=_coeff((991, 24, 1.0, 2, float("nan")), freq=True),
        lu=_lu((991, 1, 400.0, float("nan"), 400.0, float("nan"), 400.0, float("nan"))),
    )
    with pytest.raises(FieldParseError, match="no coefficient at its first stage"):
        read_constraints(dadger)


_NAN = float("nan")


def _qdef_ceiling_and_floor(
    *, floor_first: bool = False, variable: str = "QDEF"
) -> _FakeDadger:
    """Code 118 with ``variable <= 0`` (HQ 116) and ``variable >= 6`` (HQ 170)
    over stages 1-2, the floor declared first when *floor_first*."""
    ceiling = (
        (116, 1, 2),
        (116, 118, 1.0, 1, variable),
        (116, 1, _NAN, 0.0, _NAN, 0.0, _NAN, 0.0),
    )
    floor = (
        (170, 1, 2),
        (170, 118, 1.0, 1, variable),
        (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
    )
    first, second = (floor, ceiling) if floor_first else (ceiling, floor)
    return _FakeDadger(
        hq=_decl(first[0], second[0]),
        cq=_coeff(first[1], second[1], tipo=True),
        lq=_lu(first[2], second[2]),
    )


def test_conflicting_single_plant_flow_restrictions_stay_generic() -> None:
    census = read_constraints(_qdef_ceiling_and_floor())
    ids = {r.constraint_id for r in census.to_generic if r.family == "HQ"}
    assert ids == {116, 170}
    assert not [r for r in census.to_bounds if r.family == "HQ"]
    assert census.bound_conflicts == (
        BoundConflict(
            family="HQ",
            code=118,
            variable="QDEF",
            constraint_ids=(116, 170),
            stage_index=0,
            block=0,
            floor=6.0,
            ceiling=0.0,
        ),
    )


def test_conflicting_flow_restrictions_are_split_whatever_their_order() -> None:
    """The source model violates the cheaper restriction, not the later one."""
    floor_first = read_constraints(_qdef_ceiling_and_floor(floor_first=True))
    assert floor_first.bound_conflicts
    assert (
        floor_first.bound_conflicts
        == read_constraints(_qdef_ceiling_and_floor()).bound_conflicts
    )


def test_overlapping_single_plant_flow_restrictions_stay_bounds() -> None:
    dadger = _FakeDadger(
        hq=_decl((116, 1, 2), (170, 1, 2)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, 1.0, 1, "QDEF"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 10.0, _NAN, 10.0, _NAN, 10.0),
            (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
        ),
    )
    census = read_constraints(dadger)
    assert {r.constraint_id for r in census.to_bounds} == {116, 170}
    assert census.bound_conflicts == ()


def test_negated_floor_conflicts_with_a_ceiling() -> None:
    """``-QDEF <= -6`` is the floor ``QDEF >= 6``."""
    dadger = _FakeDadger(
        hq=_decl((116, 1, 1), (170, 1, 1)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, -1.0, 1, "QDEF"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 0.0, _NAN, 0.0, _NAN, 0.0),
            (170, 1, _NAN, -6.0, _NAN, -6.0, _NAN, -6.0),
        ),
    )
    [conflict] = read_constraints(dadger).bound_conflicts
    assert (conflict.floor, conflict.ceiling) == (6.0, 0.0)


def test_flow_restrictions_on_disjoint_stages_do_not_conflict() -> None:
    dadger = _FakeDadger(
        hq=_decl((116, 1, 1), (170, 2, 2)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, 1.0, 2, "QDEF"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 0.0, _NAN, 0.0, _NAN, 0.0),
            (170, 2, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
        ),
    )
    assert read_constraints(dadger).bound_conflicts == ()


def test_conflict_on_a_later_block_reports_that_block() -> None:
    dadger = _FakeDadger(
        hq=_decl((116, 1, 1), (170, 1, 1)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, 1.0, 1, "QDEF"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 10.0, _NAN, 10.0, _NAN, 0.0),
            (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
        ),
    )
    [conflict] = read_constraints(dadger).bound_conflicts
    assert (conflict.stage_index, conflict.block) == (0, 2)


def test_flow_restrictions_on_different_variables_do_not_conflict() -> None:
    dadger = _FakeDadger(
        hq=_decl((116, 1, 1), (170, 1, 1)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, 1.0, 1, "QTUR"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 0.0, _NAN, 0.0, _NAN, 0.0),
            (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
        ),
    )
    assert read_constraints(dadger).bound_conflicts == ()


def test_conflicting_flow_restrictions_emit_two_soft_generic_constraints() -> None:
    census = read_constraints(_qdef_ceiling_and_floor())
    id_map = DecompIdMap(bus_codes=(1,), bus_names=("SE",), hydro_codes=(118,))
    df = pd.DataFrame({118: {}}).T
    df.index.name = "codigo_usina"
    effective = EffectiveCadastro(base=df, n_stages=2, stage_varying={})
    calendar = [_stage(0, 3), _stage(1, 3)]

    result = emit_rhq_rhv_generics(
        make_decomp_case(Path("unused"), calendar=calendar),
        id_map,
        census=census,
        pumping_station_ids={},
        effective=effective,
        flow_penalty=45000.0,
        volume_penalty=12_500_000.0,
    )

    assert result is not None
    by_name = {c["name"]: c for c in result.constraints}
    assert set(by_name) == {"HQ_116", "HQ_170"}
    assert {c["expression"] for c in by_name.values()} == {"hydro_outflow(0)"}
    assert all(c["slack"]["enabled"] for c in by_name.values())
    assert by_name["HQ_116"]["slack"] == by_name["HQ_170"]["slack"]


def test_bound_conflicts_diagnostic_names_plant_restrictions_and_limits() -> None:
    [conflict] = read_constraints(_qdef_ceiling_and_floor()).bound_conflicts
    diagnostic = bound_conflicts_diagnostic([conflict], {118: "BILLINGS"})
    assert diagnostic is not None
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [
        [118, "BILLINGS", "QDEF", "HQ 116, HQ 170", 0, 0, 6.0, 0.0]
    ]
    text = f"{diagnostic.summary} {diagnostic.remediation}"
    for leak in ("docs/", "plans/", "~/git", "ticket-", "epic-", "_"):
        assert leak not in text


def test_bound_conflicts_diagnostic_is_coded_and_counts_the_conflicts() -> None:
    conflicts = read_constraints(_qdef_ceiling_and_floor()).bound_conflicts
    diagnostic = bound_conflicts_diagnostic(conflicts, {118: "BILLINGS"})
    assert diagnostic is not None
    assert diagnostic.code == "decomp-conflicting-flow-restrictions"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.title == "Conflicting flow restrictions kept soft (1)"
    assert diagnostic.remediation
    assert diagnostic.table is not None
    assert diagnostic.table.caption == "Stage and block ids are 0-based."


def test_bound_conflicts_diagnostic_is_none_without_conflicts() -> None:
    assert bound_conflicts_diagnostic([], {118: "BILLINGS"}) is None


def test_screen_constraints_reports_unknown_entities_then_conflicts() -> None:
    """A QDEF conflict on plant 118 and an HQ on a missing pumping station."""
    dadger = _FakeDadger(
        hq=_decl((116, 1, 2), (170, 1, 2), (180, 1, 2)),
        cq=_coeff(
            (116, 118, 1.0, 1, "QDEF"),
            (170, 118, 1.0, 1, "QDEF"),
            (180, 4, 1.0, 1, "QBOM"),
            tipo=True,
        ),
        lq=_lu(
            (116, 1, _NAN, 0.0, _NAN, 0.0, _NAN, 0.0),
            (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
            (180, 1, _NAN, 5.0, _NAN, 5.0, _NAN, 5.0),
        ),
    )

    census, diagnostics = screen_constraints(
        read_constraints(dadger),
        hydro_codes=(118,),
        coupling_only_codes=(),
        thermal_codes=(),
        pumping_codes=(),
        diversion_codes=(),
        plant_names={118: "BILLINGS"},
        dadger_path="dadger.rv0",
    )

    assert {r.constraint_id for r in (*census.to_bounds, *census.to_generic)} == {
        116,
        170,
    }
    assert [d.code for d in diagnostics] == [
        "decomp-rhq-qbom-no-station",
        "decomp-conflicting-flow-restrictions",
    ]
    conflicts = diagnostics[1].table
    assert conflicts is not None
    assert conflicts.rows == [
        [118, "BILLINGS", "QDEF", "HQ 116, HQ 170", 0, 0, 6.0, 0.0]
    ]


def test_a_flow_floor_below_its_ceiling_is_no_conflict() -> None:
    dadger = _FakeDadger(
        hq=_decl((116, 1, 2), (170, 1, 2)),
        cq=_coeff((116, 118, 1.0, 1, "QDEF"), (170, 118, 1.0, 1, "QDEF"), tipo=True),
        lq=_lu(
            (116, 1, _NAN, 10.0, _NAN, 10.0, _NAN, 10.0),
            (170, 1, 6.0, _NAN, 6.0, _NAN, 6.0, _NAN),
        ),
    )
    assert read_constraints(dadger).bound_conflicts == ()


# ---------------------------------------------------------------------------
# drop_unknown_entities
# ---------------------------------------------------------------------------


def _record(
    family: str, constraint_id: int, *terms: ConstraintTerm
) -> ConstraintRecord:
    per_block = family in ("RE", "HQ")
    return ConstraintRecord(
        family=family,
        constraint_id=constraint_id,
        stage_start=0,
        stage_end=0,
        terms=terms,
        bounds={0: StageBounds(lower=(None,), upper=(10.0,))},
        per_block=per_block,
    )


def _screen(*records: ConstraintRecord) -> tuple[ConstraintCensus, list]:
    census = ConstraintCensus(
        by_family={},
        to_bounds=tuple(r for r in records if lowers_to_bound(r)),
        to_generic=tuple(r for r in records if not lowers_to_bound(r)),
    )
    return drop_unknown_entities(
        census,
        hydro_codes=(5, 6),
        coupling_only_codes=(7,),
        thermal_codes=(20,),
        pumping_codes=(2,),
    )


def test_drop_unknown_entities_keeps_a_census_on_known_entities() -> None:
    known = (
        _record(
            "RE",
            1,
            ConstraintTerm(code=20, coefficient=1.0, variable="thermal_generation"),
        ),
        _record("HQ", 2, ConstraintTerm(code=2, coefficient=1.0, variable="QBOM")),
        _record("HV", 3, ConstraintTerm(code=5, coefficient=1.0, variable="VARM")),
    )
    census, diagnostics = _screen(*known)

    assert diagnostics == []
    assert (*census.to_bounds, *census.to_generic) == known


def test_drop_unknown_entities_leaves_out_bound_and_generic_records_alike() -> None:
    single = _record("HV", 7, ConstraintTerm(code=99, coefficient=1.0, variable="VARM"))
    multi = _record(
        "HV",
        8,
        ConstraintTerm(code=5, coefficient=1.0, variable="VARM"),
        ConstraintTerm(code=98, coefficient=1.0, variable="VARM"),
    )
    census, diagnostics = _screen(single, multi)

    assert census.to_bounds == ()
    assert census.to_generic == ()
    [diagnostic] = diagnostics
    assert diagnostic.code == "decomp-rhv-varm-plant-uncadastred"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [[7, 99], [8, 98]]


@pytest.mark.parametrize(
    ("family", "variable", "code"),
    [
        ("RE", "generation", "decomp-re-plant-not-operated"),
        ("HQ", "QDEF", "decomp-rhq-plant-not-operated"),
        ("HQ", "QTUR", "decomp-rhq-plant-not-operated"),
        ("HQ", "QDES", "decomp-rhq-plant-not-operated"),
        ("HQ", "QVER", "decomp-rhq-plant-not-operated"),
        ("HV", "VDEF", "decomp-rhv-varm-plant-uncadastred"),
        ("HV", "VDES", "decomp-rhv-varm-plant-uncadastred"),
    ],
)
def test_drop_unknown_entities_leaves_out_every_term_on_a_plant_not_operated(
    family: str, variable: str, code: str
) -> None:
    on_operated = _record(
        family, 1, ConstraintTerm(code=5, coefficient=1.0, variable=variable)
    )
    not_operated = _record(
        family, 2, ConstraintTerm(code=99, coefficient=1.0, variable=variable)
    )

    census, diagnostics = _screen(on_operated, not_operated)

    assert (*census.to_bounds, *census.to_generic) == (on_operated,)
    [diagnostic] = diagnostics
    assert diagnostic.code == code
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [[2, 99]]


def test_drop_unknown_entities_reports_each_kind_of_term_once() -> None:
    _, diagnostics = _screen(
        _record(
            "RE",
            1,
            ConstraintTerm(code=30, coefficient=1.0, variable="thermal_generation"),
        ),
        _record("HQ", 2, ConstraintTerm(code=4, coefficient=1.0, variable="QBOM")),
        _record("HV", 3, ConstraintTerm(code=4, coefficient=1.0, variable="VBOM")),
        _record("HV", 4, ConstraintTerm(code=4, coefficient=1.0, variable="VBOM")),
    )

    assert [(d.code, d.table.rows if d.table else None) for d in diagnostics] == [
        ("decomp-re-thermal-not-normal", [[1, 30]]),
        ("decomp-rhq-qbom-no-station", [[2, 4]]),
        ("decomp-rhv-vbom-no-station", [[3, 4], [4, 4]]),
    ]


def test_drop_unknown_entities_leaves_out_their_bound_conflicts() -> None:
    census = read_constraints(_qdef_ceiling_and_floor(variable="QBOM"))
    assert census.bound_conflicts

    screened, diagnostics = drop_unknown_entities(
        census,
        hydro_codes=(118,),
        coupling_only_codes=(),
        thermal_codes=(),
        pumping_codes=(),
    )

    assert screened.bound_conflicts == ()
    assert screened.to_generic == ()
    assert [d.code for d in diagnostics] == ["decomp-rhq-qbom-no-station"]


def _fu(code: int, coefficient: float = 1.0) -> ConstraintTerm:
    return ConstraintTerm(code=code, coefficient=coefficient, variable="generation")


def test_drop_unknown_entities_leaves_a_coupling_only_plant_out_of_the_sum() -> None:
    """Plant 7's UH record gives no initial volume, so DECOMP does not operate
    it and its FU term adds nothing: the term is left out and the rest of
    each constraint is kept, lowered anew, so constraint 1 becomes a bound."""
    to_bound = _record("RE", 1, _fu(5), _fu(7))
    still_generic = _record("RE", 2, _fu(5), _fu(6), _fu(7, 2.0))

    census, diagnostics = _screen(to_bound, still_generic)

    assert census.to_bounds == (_record("RE", 1, _fu(5)),)
    assert census.to_generic == (_record("RE", 2, _fu(5), _fu(6)),)
    [diagnostic] = diagnostics
    assert diagnostic.code == "decomp-re-term-coupling-only-plant"
    assert diagnostic.severity is Severity.INFO
    assert diagnostic.table is not None
    assert diagnostic.table.columns == ["Constraint", "Plant code"]
    assert diagnostic.table.rows == [[1, 7], [2, 7]]


def test_a_constraint_only_on_coupling_only_plants_is_left_out() -> None:
    census, diagnostics = _screen(_record("RE", 1, _fu(7)))

    assert (*census.to_bounds, *census.to_generic) == ()
    [diagnostic] = diagnostics
    assert diagnostic.code == "decomp-re-plant-not-operated"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.table is not None
    assert diagnostic.table.rows == [[1, 7]]


def test_a_constraint_left_out_reports_only_the_term_that_left_it_out() -> None:
    census, diagnostics = _screen(
        _record(
            "RE",
            1,
            _fu(7),
            ConstraintTerm(code=30, coefficient=1.0, variable="thermal_generation"),
        )
    )

    assert (*census.to_bounds, *census.to_generic) == ()
    assert [(d.code, d.table.rows if d.table else None) for d in diagnostics] == [
        ("decomp-re-thermal-not-normal", [[1, 30]])
    ]


# ---------------------------------------------------------------------------
# Zero terms, blank tipos and diversion terms on plants without a channel
# ---------------------------------------------------------------------------


def test_a_term_zero_at_every_stage_is_left_out_and_the_rest_lowers_anew() -> None:
    """``0·QVER`` adds nothing, so constraint 12 is a single ``QDEF`` term and
    lowers to an outflow bound, as a one-term restriction does."""
    dadger = _FakeDadger(
        hq=_decl((12, 1, 1)),
        cq=_coeff((12, 118, 1.0, 1, "QDEF"), (12, 118, 0.0, 1, "QVER"), tipo=True),
        lq=_lu((12, 1, _NAN, 100.0, _NAN, 100.0, _NAN, 100.0)),
    )

    census = read_constraints(dadger)

    record = _only(census.to_bounds, 12)
    assert [term.variable for term in record.terms] == ["QDEF"]
    assert [
        (z.family, z.constraint_id, z.code, z.variable, z.others)
        for z in census.zero_terms
    ] == [("HQ", 12, 118, "QVER", 1)]


def test_a_term_zero_at_some_stages_only_is_kept() -> None:
    dadger = _FakeDadger(
        hv=_decl((7, 1, 2)),
        cv=_coeff(
            (7, 40, 1.0, 1, "VARM"),
            (7, 41, 0.0, 1, "VARM"),
            (7, 41, 0.5, 2, "VARM"),
            tipo=True,
        ),
        lv=_lv((7, 1, _NAN, 900.0)),
    )

    census = read_constraints(dadger)

    assert [term.code for term in _only(census.to_generic, 7).terms] == [40, 41]
    assert census.zero_terms == ()


def test_a_constraint_with_only_zero_terms_is_left_out() -> None:
    dadger = _FakeDadger(
        hv=_decl((7, 1, 2)),
        cv=_coeff((7, 40, 0.0, 1, "VARM"), tipo=True),
        lv=_lv((7, 1, _NAN, 900.0)),
    )

    census = read_constraints(dadger)

    assert (*census.to_bounds, *census.to_generic) == ()
    assert census.by_family["HV"] == ()
    assert [(z.constraint_id, z.others) for z in census.zero_terms] == [(7, 0)]


def test_a_constraint_with_only_zero_terms_and_limits_excluding_zero_is_refused() -> (
    None
):
    """No operation meets ``0 >= 100``, so the reader stops, naming the record."""
    dadger = _FakeDadger(
        hv=_decl((7, 1, 2)),
        cv=_coeff((7, 40, 0.0, 1, "VARM"), tipo=True),
        lv=_lv((7, 1, _NAN, 900.0), (7, 2, 100.0, 900.0)),
    )

    with pytest.raises(FieldParseError, match=r"HV 7.*stage 2") as err:
        read_constraints(dadger)
    assert err.value.field == "HV 7"


def test_screen_constraints_notes_the_zero_terms_left_out() -> None:
    dadger = _FakeDadger(
        hq=_decl((12, 1, 1)),
        cq=_coeff((12, 118, 1.0, 1, "QDEF"), (12, 118, 0.0, 1, "QVER"), tipo=True),
        lq=_lu((12, 1, _NAN, 100.0, _NAN, 100.0, _NAN, 100.0)),
        hv=_decl((7, 1, 1)),
        cv=_coeff((7, 40, 0.0, 1, "VARM"), tipo=True),
        lv=_lv((7, 1, _NAN, 900.0)),
    )

    _, diagnostics = screen_constraints(
        read_constraints(dadger),
        hydro_codes=(40, 118),
        coupling_only_codes=(),
        thermal_codes=(),
        pumping_codes=(),
        diversion_codes=(),
        plant_names={},
        dadger_path="dadger.rv0",
    )

    [note] = diagnostics
    assert note.code == "decomp-constraint-zero-terms-left-out"
    assert note.severity is Severity.INFO
    assert note.table is not None
    assert note.table.columns == ["Constraint", "Plant code", "Variable", "Other terms"]
    assert note.table.rows == [["HQ 12", 118, "QVER", 1], ["HV 7", 40, "VARM", 0]]


def test_screen_constraints_leaves_out_the_zero_terms_of_a_constraint_it_drops() -> (
    None
):
    """Constraint 12 is left out for its term on plant 99, which the case
    lacks; its zero term is not reported a second time."""
    dadger = _FakeDadger(
        hq=_decl((12, 1, 1)),
        cq=_coeff(
            (12, 99, 1.0, 1, "QDEF"),
            (12, 118, 1.0, 1, "QDEF"),
            (12, 118, 0.0, 1, "QVER"),
            tipo=True,
        ),
        lq=_lu((12, 1, _NAN, 100.0, _NAN, 100.0, _NAN, 100.0)),
    )

    _, diagnostics = screen_constraints(
        read_constraints(dadger),
        hydro_codes=(118,),
        coupling_only_codes=(),
        thermal_codes=(),
        pumping_codes=(),
        diversion_codes=(),
        plant_names={},
        dadger_path="dadger.rv0",
    )

    assert [d.code for d in diagnostics] == ["decomp-rhq-plant-not-operated"]


@pytest.mark.parametrize(
    "blank", ["", "  ", _NAN, None], ids=["empty", "spaces", "nan", "none"]
)
@pytest.mark.parametrize(
    ("family", "register"),
    [("HQ", "cq"), ("HV", "cv")],
)
def test_a_blank_tipo_is_refused_naming_the_record(
    family: str, register: str, blank: object
) -> None:
    decl, limit = (_decl((7, 1, 1)), _lv((7, 1, _NAN, 900.0)))
    if family == "HQ":
        limit = _lu((7, 1, _NAN, 90.0, _NAN, 90.0, _NAN, 90.0))
    dadger = _FakeDadger(
        **{
            family.lower(): decl,
            register: _coeff((7, 40, 1.0, 1, blank), tipo=True),
            {"HQ": "lq", "HV": "lv"}[family]: limit,
        }
    )

    with pytest.raises(FieldParseError, match=rf"{family} 7.*no tipo") as err:
        read_constraints(dadger)
    assert err.value.field == f"{register.upper()} tipo"


def _diversion_screen(
    *, diversion_codes: tuple[int, ...] | None
) -> tuple[ConstraintCensus, list]:
    dadger = _FakeDadger(
        hq=_decl((12, 1, 1)),
        cq=_coeff((12, 66, 1.0, 1, "QDES"), tipo=True),
        lq=_lu((12, 1, _NAN, 100.0, _NAN, 100.0, _NAN, 100.0)),
        hv=_decl((7, 1, 1), (8, 1, 1)),
        cv=_coeff(
            (7, 66, 1.0, 1, "VDES"),
            (7, 40, 1.0, 1, "VARM"),
            (8, 66, 0.0, 1, "VDES"),
            (8, 40, 1.0, 1, "VARM"),
            tipo=True,
        ),
        lv=_lv((7, 1, _NAN, 900.0), (8, 1, _NAN, 900.0)),
    )
    return screen_constraints(
        read_constraints(dadger),
        hydro_codes=(40, 66),
        coupling_only_codes=(),
        thermal_codes=(),
        pumping_codes=(),
        diversion_codes=diversion_codes,
        plant_names={66: "SALTO GRANDE"},
        dadger_path="dadger.rv0",
    )


def test_a_diversion_term_on_a_plant_without_a_channel_is_refused() -> None:
    """Plant 66 has no ``desvio`` in ``hidr.dat`` and no ``AC DESVIO``; the
    zero ``VDES`` term of HV 8 adds nothing and does not count."""
    with pytest.raises(FieldParseError, match=r"66 \(SALTO GRANDE\)") as err:
        _diversion_screen(diversion_codes=())
    assert err.value.path == "dadger.rv0"
    assert err.value.field == "HQ 12, HV 7"


def test_a_diversion_term_on_a_plant_with_a_channel_is_kept() -> None:
    census, _ = _diversion_screen(diversion_codes=(66,))

    assert {
        (r.family, r.constraint_id) for r in (*census.to_bounds, *census.to_generic)
    } == {
        ("HQ", 12),
        ("HV", 7),
        ("HV", 8),
    }


def test_the_diversion_check_is_skipped_without_the_plants_channels() -> None:
    """``check decomp`` passes ``None`` when ``hidr.dat`` or the ``AC``
    records did not resolve, a failure its own check reports."""
    census, _ = _diversion_screen(diversion_codes=None)

    assert len((*census.to_bounds, *census.to_generic)) == 3
