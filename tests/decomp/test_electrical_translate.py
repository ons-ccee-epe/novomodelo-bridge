"""Tier-1 tests for the DECOMP side of the translation of the LIBS electrical
texts: the entity tables, the name novomodelo reads each name of the model by,
and the model as the scope of the shared translator.

The translation itself is covered in ``tests/core/test_electrical_translate.py``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.electrical_language import (
    Call,
    MalformedElectricalExpression,
    Node,
    parse_expression,
    render,
)
from novomodelo_bridge.core.electrical_translate import (
    EntityTables,
    NotConverted,
    OutsideHit,
    Translator,
    translate_call,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.core.outside_terms import OutsideTerm
from novomodelo_bridge.decomp.converters.contracts import Contract
from novomodelo_bridge.decomp.converters.electrical_constraints import (
    build_code_map,
    build_generic_outputs,
)
from novomodelo_bridge.decomp.converters.electrical_translate import (
    LibsScope,
    NameTable,
    build_name_table,
    entity_tables,
)
from novomodelo_bridge.decomp.converters.libs_electrical import (
    ElectricalAlias,
    ElectricalExpression,
    ElectricalRestriction,
    FormulaOverride,
    LibsElectricalModel,
    PeriodPatamarOverride,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from tests.decomp.conftest import weekly_calendar

if TYPE_CHECKING:
    from collections.abc import Sequence

_CONTEXT = "restriction 405 formula"


def _contract(contract_id: int, kind: str, numero: int) -> Contract:
    return Contract(
        id=contract_id,
        kind=kind,
        numero=numero,
        name=f"C{numero}",
        bus_code=1,
        stages=[],
    )


_TABLES = entity_tables(
    {
        "hydros": {261: 261, 66: 66, 285: 285, 287: 287},
        "thermals": {7: 7, 90: 90},
        "ncs_pee": {11: 0},
        "submarkets": {1: 1, 3: 3, 6: 6},
        "contracts": {4: 1, 8: 2},
    },
    {66: {1: 0, 2: 1}},
    [_contract(1, "import", 4), _contract(2, "export", 8)],
    line_map={},
    idle_hydros=(),
)


def _source_call(text: str) -> Call:
    node = parse_expression(text)
    assert isinstance(node, Call)
    return node


def _translated(
    text: str, tables: EntityTables = _TABLES
) -> Node | OutsideHit | NotConverted:
    return translate_call(_source_call(text), tables, context=_CONTEXT)


def _translate(text: str, tables: EntityTables = _TABLES) -> str:
    node = _translated(text, tables)
    assert not isinstance(node, OutsideHit | NotConverted)
    return render(node)


_SYSTEM_LOAD = "(bus_load_value(1) + bus_load_value(3) + bus_load_value(6))"


def test_entity_tables_carry_the_kind_of_each_contract() -> None:
    assert _TABLES.contract_kinds == {1: "import", 2: "export"}
    assert _translate("ener_comerc(4)") == "contract_import(1)"
    assert _translate("ener_comerc(8)") == "contract_export(2)"


_ID_MAP = DecompIdMap(
    bus_codes=(1, 2),
    bus_names=("SE", "S"),
    hydro_codes=(66, 285),
    thermal_codes=(7,),
)


def test_gnl_thermal_is_a_thermal_generation() -> None:
    tables = entity_tables(
        build_code_map(_ID_MAP, frozenset({86}), {}, []),
        {},
        [],
        line_map={},
        idle_hydros=(),
    )

    assert _translate("ger_usit(86)", tables) == "thermal_generation(86)"
    assert _translate("ger_usit(7)", tables) == "thermal_generation(7)"


def _transhipment_tables() -> EntityTables:
    return entity_tables(
        build_code_map(_ID_MAP, frozenset(), {}, []),
        {},
        [],
        line_map={(6, 1): 4},
        idle_hydros=(),
    )


def test_submarket_code_6_is_the_transhipment_bus() -> None:
    tables = _transhipment_tables()

    assert _ID_MAP.transhipment_bus_id == 6
    assert _translate("demanda(6)", tables) == "bus_load_value(6)"
    assert (
        _translate("ener_interc(6,1)", tables)
        == "line_flow(source_bus=6, target_bus=1)"
    )
    assert (
        _translate("ener_interc(1,6)", tables)
        == "line_flow(source_bus=1, target_bus=6)"
    )


def test_the_system_load_sums_every_bus_the_transhipment_bus_included() -> None:
    tables = _transhipment_tables()

    assert (
        _translate("val_demanda_sin()", tables)
        == "(bus_load_value(1) + bus_load_value(2) + bus_load_value(6))"
    )


def test_entity_tables_hold_the_lines_the_idle_plants_and_the_contract_kinds() -> None:
    contracts = [_contract(0, "import", 4), _contract(1, "export", 5)]
    with dx.collect():
        code_map = build_code_map(_ID_MAP, frozenset(), {}, contracts)

    tables = entity_tables(
        code_map, {}, contracts, line_map={(6, 1): 4, (1, 2): 5}, idle_hydros=(285,)
    )

    assert tables.lines == {(1, 6), (1, 2)}
    assert tables.parallel_lines == frozenset()
    assert tables.idle == {"hydros": {285}}
    assert code_map["hydros"][285] == 285
    assert _translated("ger_usih(285)", tables) == OutsideHit(
        "ger_usih(285)", OutsideTerm.NOT_GENERATING, "hydro plant"
    )
    assert _translate("ener_comerc(5)", tables) == "contract_export(1)"


def test_entity_tables_hold_the_pairs_more_than_one_line_joins() -> None:
    tables = entity_tables(
        build_code_map(_ID_MAP, frozenset(), {}, []),
        {},
        [],
        line_map={(6, 1): 4, (1, 6): 5, (1, 2): 6, (2, 6): 7},
        idle_hydros=(),
    )

    assert tables.lines == {(1, 2), (1, 6), (2, 6)}
    assert tables.parallel_lines == {(1, 6)}
    with pytest.raises(UnsupportedSourceError, match="is not converted yet"):
        _translated("ener_interc(1, 6)", tables)
    assert _translate("ener_interc(1, 2)", tables) == (
        "line_flow(source_bus=1, target_bus=2)"
    )


def _model(
    *,
    expressions: Sequence[tuple[str, str]] = (),
    aliases: Sequence[str] = (),
    restrictions: Sequence[ElectricalRestriction] = (),
    rules: Sequence[tuple[int, str]] = (),
) -> LibsElectricalModel:
    return LibsElectricalModel(
        expressions={
            name: ElectricalExpression(code=code, name=name, formula=formula)
            for code, (name, formula) in enumerate(expressions, start=1)
        },
        aliases={
            name: ElectricalAlias(code=code, name=name, values={})
            for code, name in enumerate(aliases, start=1)
        },
        restrictions={restriction.code: restriction for restriction in restrictions},
        rules=dict(rules),
    )


def _restriction(
    code: int,
    lhs: str | None,
    operator: str | None = None,
    rhs: str | None = None,
    *,
    overrides: Sequence[PeriodPatamarOverride] = (),
    formula_overrides: Sequence[FormulaOverride] = (),
) -> ElectricalRestriction:
    return ElectricalRestriction(
        code=code,
        lhs=lhs,
        operator=operator,
        rhs=rhs,
        is_formula=operator is None and not overrides,
        limits={},
        overrides=tuple(overrides),
        formula_overrides=tuple(formula_overrides),
    )


def _names_and_warnings(
    model: LibsElectricalModel, reserved: frozenset[str] = frozenset()
) -> tuple[NameTable, list[dx.Diagnostic]]:
    with dx.collect() as sink:
        names = build_name_table(model, reserved=reserved)
    return names, sink


def _translator(
    model: LibsElectricalModel, reserved: frozenset[str] = frozenset()
) -> Translator:
    names = build_name_table(model, reserved=reserved)
    return Translator(LibsScope(model, names), _TABLES)


_REFERRING_LHS = "val_demanda(1) - re(701) - FNESE"
_REFERRING_RHS = "se(demanda_sin <= 82000, carga_ande + peq_SE_PCHgd_SE, C_AM_cMMGD)"
_REFERRING_MODEL = _model(
    expressions=[("FNESE", "ger_usih(285) - ger_usih(287)")],
    aliases=["C_AM_cMMGD"],
    restrictions=[
        _restriction(701, "ger_usih(285) + ger_usih(287)"),
        _restriction(801, _REFERRING_LHS, "<=", _REFERRING_RHS),
    ],
)


def test_names_references_and_conditionals_translate() -> None:
    with dx.collect() as sink:
        names = build_name_table(_REFERRING_MODEL, reserved=frozenset())
    translator = Translator(LibsScope(_REFERRING_MODEL, names), _TABLES)

    assert (
        translator.relation(_REFERRING_LHS, "<=", _REFERRING_RHS, context=_CONTEXT).text
        == "bus_load_value(1) - @restriction_701_formula - @FNESE <= "
        f"if({_SYSTEM_LOAD} <= 82000, @carga_ande + @peq_SE_PCHgd_SE, @C_AM_cMMGD)"
    )
    assert names.reference(701) == "restriction_701_formula"
    assert (
        translator.formula("ger_usih(285) + ger_usih(287)", context=_CONTEXT).text
        == "hydro_generation(285) + hydro_generation(287)"
    )
    assert sink == []


def test_sanitization_is_deterministic_and_warned() -> None:
    reserved = frozenset({"rho_eq_h0"})
    forward = _names_and_warnings(
        _model(expressions=[("A-B", "1"), ("A_B", "2")], aliases=["rho_eq_h0"]),
        reserved,
    )
    backward = _names_and_warnings(
        _model(expressions=[("A_B", "2"), ("A-B", "1")], aliases=["rho_eq_h0"]),
        reserved,
    )

    assert forward == backward
    names, [warning] = forward
    assert names.alias("rho_eq_h0") == "rho_eq_h0_2"
    assert names.expression("A-B") == "A_B_2"
    assert names.expression("A_B") == "A_B"
    assert warning.code == "decomp-electrical-name-sanitized"
    assert warning.severity is dx.Severity.INFO
    assert warning.category == "Special constraints"
    assert warning.table is not None
    assert warning.table.columns == ["Name", "Kind", "Emitted as", "Reason"]
    assert warning.table.rows == [
        ["A-B", "expression", "A_B_2", "invalid identifier"],
        ["rho_eq_h0", "alias", "rho_eq_h0_2", "collides with rho_eq_h0"],
    ]


def test_sanitized_names_take_suffixes_by_kind_then_by_name() -> None:
    model = _model(
        expressions=[("A.B", "1"), ("A-B", "1")],
        aliases=["peq-A-SE", "A+B"],
        restrictions=[_restriction(1, "peq_A_SE")],
    )

    names, [warning] = _names_and_warnings(model, frozenset({"A_B", "peq_A_SE"}))

    assert warning.table is not None
    assert warning.table.rows == [
        ["A-B", "expression", "A_B_2", "invalid identifier"],
        ["A.B", "expression", "A_B_3", "invalid identifier"],
        ["A+B", "alias", "A_B_4", "invalid identifier"],
        ["peq-A-SE", "alias", "peq_A_SE_2", "invalid identifier"],
        ["peq_A_SE", "data term", "peq_A_SE_3", "collides with peq_A_SE"],
    ]
    assert names.data("peq_A_SE") == "peq_A_SE_3"


@pytest.mark.parametrize(
    ("name", "emitted"),
    [("1x", "_1x"), ("x y", "x_y"), ("²x", "_²x"), ("C.A-M", "C_A_M")],
)
def test_an_invalid_name_becomes_an_identifier(name: str, emitted: str) -> None:
    names, [warning] = _names_and_warnings(_model(aliases=[name]))

    assert names.alias(name) == emitted
    assert warning.code == "decomp-electrical-name-sanitized"


def test_valid_names_pass_verbatim_without_a_warning() -> None:
    model = _model(
        expressions=[("Ação", "1"), ("_x1", "2")],
        aliases=["Δp", "C_AM_cMMGD"],
        restrictions=[_restriction(1, "peq_N_PCHgd_SE + carga_ande")],
    )

    names, warnings = _names_and_warnings(model, frozenset({"rho_eq_h0"}))

    assert [names.expression("Ação"), names.expression("_x1")] == ["Ação", "_x1"]
    assert [names.alias("Δp"), names.alias("C_AM_cMMGD")] == ["Δp", "C_AM_cMMGD"]
    assert [names.data("peq_N_PCHgd_SE"), names.data("carga_ande")] == [
        "peq_N_PCHgd_SE",
        "carga_ande",
    ]
    assert warnings == []


def test_a_deck_name_colliding_with_a_generated_name_is_sanitized() -> None:
    model = _model(
        expressions=[("restriction_701_formula", "1")],
        restrictions=[
            _restriction(701, "ger_usih(285)"),
            _restriction(801, "re(701) + restriction_701_formula"),
        ],
    )

    with dx.collect() as sink:
        translator = _translator(model)

    assert (
        translator.formula("re(701) + restriction_701_formula", context=_CONTEXT).text
        == "@restriction_701_formula + @restriction_701_formula_2"
    )
    [warning] = sink
    assert warning.table is not None
    assert warning.table.rows == [
        [
            "restriction_701_formula",
            "expression",
            "restriction_701_formula_2",
            "collides with restriction_701_formula",
        ]
    ]


def test_a_generated_name_another_conversion_declares_fails() -> None:
    with pytest.raises(ValueError, match=r"\['restriction_701_formula'\]"):
        build_name_table(
            _REFERRING_MODEL, reserved=frozenset({"restriction_701_formula"})
        )


def test_every_text_of_the_model_is_read_for_citations() -> None:
    model = _model(
        expressions=[("E", "re(1) + peq_E_SE")],
        restrictions=[
            *(_restriction(code, "1") for code in range(1, 6)),
            _restriction(6, "ger_usih(285)", "<=", "re(2) + peq_R_SE"),
            _restriction(
                7,
                None,
                overrides=[
                    PeriodPatamarOverride(0, 0, None, "re(3)", "<=", "peq_O_SE")
                ],
            ),
            _restriction(
                8,
                "1",
                formula_overrides=[FormulaOverride(0, 0, 1, "re(4) + peq_F_SE")],
            ),
        ],
        rules=[(1, "re(5) > peq_C_SE")],
    )

    names, _ = _names_and_warnings(model)

    assert [names.reference(code) for code in range(1, 6)] == [
        f"restriction_{code}_formula" for code in range(1, 6)
    ]
    assert [names.data(f"peq_{series}_SE") for series in "EROFC"] == [
        f"peq_{series}_SE" for series in "EROFC"
    ]


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (
            _model(expressions=[("E", "1 +")]),
            "expression E: electrical expression '1 +', position 3: expected an "
            "operand but the text ends",
        ),
        (
            _model(restrictions=[_restriction(9, "1", "<=", "x @ y")]),
            "restriction 9: electrical expression 'x @ y', position 2: unexpected "
            "character '@'",
        ),
        (
            _model(rules=[(3, "demanda_sin")]),
            "activation rule 3: electrical expression 'demanda_sin', position 11: "
            "expected a comparison operator (<, <=, >, >=, ==) but the text ends",
        ),
    ],
)
def test_a_text_that_does_not_parse_names_where_it_is(
    model: LibsElectricalModel, message: str
) -> None:
    with pytest.raises(ValueError) as caught:
        build_name_table(model, reserved=frozenset())

    assert str(caught.value) == message


_OVERRIDE_ONLY_MODEL = _model(
    restrictions=[
        _restriction(
            402,
            None,
            overrides=[PeriodPatamarOverride(0, 0, None, "ger_usih(285)", "<=", "1")],
        )
    ]
)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "re(999)",
            "electrical expression 're(999)': re(999): restriction 999 is not declared",
        ),
        (
            "re(402)",
            "electrical expression 're(402)': re(402): restriction 402 has no "
            "formula of its own; it is declared only by per-period rows",
        ),
    ],
)
def test_a_reference_without_a_formula_to_read_fails_naming_the_context(
    text: str, message: str
) -> None:
    with pytest.raises(MalformedElectricalExpression) as caught:
        _translator(_OVERRIDE_ONLY_MODEL).formula(text, context=_CONTEXT)

    assert str(caught.value) == f"{_CONTEXT}: {message}"


def test_a_load_as_an_lp_term_read_only_by_a_rule_reads_the_value_unlisted() -> None:
    model = _model(
        expressions=[("E", "demanda(1)")],
        restrictions=[
            replace(_restriction(801, "ger_usih(285)", "<=", "100"), habilita=1)
        ],
        rules=[(1, "E > 1")],
    )

    with dx.collect() as collected:
        outputs = build_generic_outputs(
            model,
            weekly_calendar(1),
            _TABLES,
            {},
            reserved=frozenset(),
            taken=frozenset(),
            default_penalty=1.0,
        )

    assert outputs.expressions == [{"name": "E", "expression": "bus_load_value(1)"}]
    assert [record["active_when"] for record in outputs.constraints] == ["@E > 1"]
    assert "decomp-electrical-demand-in-cmo" not in {d.code for d in collected}


def test_a_declared_expression_shadows_an_alias_of_the_same_name() -> None:
    model = _model(expressions=[("X", "ger_usih(285)")], aliases=["X", "Y"])

    names, [warning] = _names_and_warnings(model)

    assert (
        Translator(LibsScope(model, names), _TABLES)
        .formula("X + Y", context=_CONTEXT)
        .text
        == "@X + @Y"
    )
    with pytest.raises(KeyError):
        names.alias("X")
    assert warning.code == "decomp-electrical-alias-shadowed"
    assert warning.severity is dx.Severity.INFO
    assert warning.category == "Special constraints"
    assert warning.table is not None
    assert warning.table.columns == ["Name"]
    assert warning.table.rows == [["X"]]
    assert "read the expression" in warning.summary


def test_a_declared_name_shadows_a_data_term() -> None:
    model = _model(
        expressions=[("peq_A_SE", "1")],
        aliases=["carga_ande"],
        restrictions=[_restriction(1, "carga_ande + peq_A_SE + peq_B_SE")],
    )

    names, [warning] = _names_and_warnings(model)

    assert (
        Translator(LibsScope(model, names), _TABLES)
        .formula("carga_ande() + peq_A_SE + peq_B_SE", context=_CONTEXT)
        .text
        == "@carga_ande + @peq_A_SE + @peq_B_SE"
    )
    assert names.data("peq_B_SE") == "peq_B_SE"
    for shadowed in ("carga_ande", "peq_A_SE"):
        with pytest.raises(KeyError):
            names.data(shadowed)
    assert warning.code == "decomp-electrical-data-alias-shadowed"
    assert warning.severity is dx.Severity.INFO
    assert warning.category == "Special constraints"
    assert warning.table is not None
    assert warning.table.columns == ["Name", "Declared as"]
    assert warning.table.rows == [["carga_ande", "alias"], ["peq_A_SE", "expression"]]
    assert "parameter" in warning.summary


def test_bare_and_called_data_terms_read_the_same_parameter() -> None:
    model = _model(restrictions=[_restriction(1, "carga_ande() + peq_A_SE")])

    translator = _translator(model, frozenset({"carga_ande"}))

    assert (
        translator.formula(
            "carga_ande() - carga_ande + peq_A_SE() - peq_A_SE", context=_CONTEXT
        ).text
        == "@carga_ande_2 - @carga_ande_2 + @peq_A_SE - @peq_A_SE"
    )
