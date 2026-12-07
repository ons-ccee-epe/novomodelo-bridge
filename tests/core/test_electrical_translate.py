"""Tier-1 tests for the translation of the source model's electrical texts into
novomodelo's neutral vocabulary and ids, against a fake scope and synthetic
entity tables.

DECOMP's LIBS model as a translation scope is covered in
``tests/decomp/test_electrical_translate.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pytest

from novomodelo_bridge.core.diagnostics import Severity
from novomodelo_bridge.core.electrical_language import (
    Call,
    Keyword,
    MalformedElectricalExpression,
    Node,
    Number,
    Param,
    parse_expression,
    render,
)
from novomodelo_bridge.core.electrical_translate import (
    FLOW_TERMS,
    EntityTables,
    NamedText,
    NotConverted,
    OutsideHit,
    Translation,
    Translator,
    load_term_diagnostic,
    translate_call,
    translate_flow_formula,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.core.outside_terms import OutsideTerm
from novomodelo_bridge.novomodelo.constraint_expr import SUPPORTED_KINDS

if TYPE_CHECKING:
    from collections.abc import Callable

_CONTEXT = "restriction 405 formula"

# Plant 46 generates nothing; a line joins buses 0 and 2 only; plant 285 has
# both its machine sets on bus 2.
_TABLES = EntityTables(
    code_map={
        "hydros": {261: 14, 66: 3, 285: 20, 287: 21},
        "thermals": {7: 2, 90: 5},
        "ncs_pee": {11: 0},
        "submarkets": {1: 0, 3: 2, 6: 4},
        "contracts": {4: 1, 8: 2},
    },
    machine_sets={66: {1: 0, 2: 4}, 285: {1: 2, 2: 2}},
    contract_kinds={1: "import", 2: "export"},
    lines=frozenset({(0, 2)}),
    idle={"hydros": frozenset({46})},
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


@dataclass
class _Scope:
    """Reads each name as ``@<kind>_<name>``, so a test sees which lookup
    translated it, and records each ``re(R)`` it is asked for. A name
    ``bodies`` holds, by the name it is read as, is a named expression, and
    every other one a parameter."""

    expressions: frozenset[str] = frozenset()
    aliases: frozenset[str] = frozenset()
    references: list[tuple[int, str]] = field(default_factory=list)
    bodies: dict[str, str] = field(default_factory=dict)

    def is_expression(self, name: str) -> bool:
        return name in self.expressions

    def is_alias(self, name: str) -> bool:
        return name in self.aliases

    def expression(self, name: str) -> Node:
        return Param(f"expression_{name}")

    def alias(self, name: str) -> Node:
        return Param(f"alias_{name}")

    def data(self, name: str) -> Node:
        return Param(f"data_{name}")

    def reference(self, code: int, where: str) -> Node:
        self.references.append((code, where))
        return Param(f"restriction_{code}_formula")

    def body(self, name: str) -> NamedText | None:
        if name not in self.bodies:
            return None
        return NamedText(self.bodies[name], f"expression {name}")


def _translator(scope: _Scope | None = None) -> Translator:
    return Translator(_Scope() if scope is None else scope, _TABLES)


_SYSTEM_LOAD = "(bus_load_value(0) + bus_load_value(2) + bus_load_value(4))"


@pytest.mark.parametrize(
    ("source", "neutral"),
    [
        ("ger_usih(261)", "hydro_generation(14)"),
        ("ger_usit(90)", "thermal_generation(5)"),
        ("ger_pee(11)", "non_controllable_generation(0)"),
        ("disp_usih(261)", "hydro_availability(14)"),
        ("demanda(6)", "bus_load_value(4)"),
        ("val_demanda(1)", "bus_load_value(0)"),
        ("demanda_sin()", _SYSTEM_LOAD),
        ("val_demanda_sin()", _SYSTEM_LOAD),
        ("ener_comerc(4)", "contract_import(1)"),
        ("ener_comerc(8)", "contract_export(2)"),
        ("ener_interc(3,1)", "line_flow(source_bus=2, target_bus=0)"),
        ("ger_conjh(66,2)", "hydro_generation(3, bus=4)"),
        ("ger_conjh(66,1)", "hydro_generation(3, bus=0)"),
    ],
)
def test_each_source_term_becomes_its_neutral_term(source: str, neutral: str) -> None:
    assert _translate(source) == neutral


def test_pair_and_bus_arguments_are_keyword_nodes() -> None:
    line = translate_call(_source_call("ener_interc(3,1)"), _TABLES, context=_CONTEXT)
    group = translate_call(_source_call("ger_conjh(66,1)"), _TABLES, context=_CONTEXT)

    assert line == Call(
        "line_flow",
        (Keyword("source_bus", Number("2")), Keyword("target_bus", Number("0"))),
    )
    assert group == Call("hydro_generation", (Number("3"), Keyword("bus", Number("0"))))


@pytest.mark.parametrize(
    ("source", "form"),
    [
        ("ger_usih(261,2)", "ger_usih(code)"),
        ("ger_usih(261, 1E0)", "ger_usih(code)"),
        ("ger_usit(90, 1)", "ger_usit(code)"),
        ("ger_pee(11, 1)", "ger_pee(code)"),
        ("disp_usih(261, 1)", "disp_usih(code)"),
        ("val_demanda(1,1)", "val_demanda(code)"),
        ("ener_comerc(8, 0)", "ener_comerc(contract)"),
        ("val_demanda_sin(1)", "val_demanda_sin()"),
        ("val_demanda_sin(03)", "val_demanda_sin()"),
        ("ger_conjh(66,1,2)", "ger_conjh(plant, machine_set)"),
        ("ger_conjh(66, 2, 1.0)", "ger_conjh(plant, machine_set)"),
        ("demanda(1, 2)", "demanda(code)"),
        ("demanda_sin(2)", "demanda_sin()"),
    ],
)
def test_a_block_argument_is_refused(source: str, form: str) -> None:
    with pytest.raises(MalformedElectricalExpression) as caught:
        _translate(source)

    assert str(caught.value) == (
        f"{_CONTEXT}: {render(_source_call(source))}: wrong number of arguments; "
        f"expected {form}"
    )


_ABSENT = OutsideTerm.ABSENT
_IDLE = OutsideTerm.NOT_GENERATING
_NO_LINE = OutsideTerm.NO_LINE
_SHARED_BUS = OutsideTerm.SHARED_BUS


@pytest.mark.parametrize(
    ("source", "cause", "missing"),
    [
        ("ger_usih(999)", _ABSENT, "hydro plant"),
        ("ger_usih(46)", _IDLE, "hydro plant"),
        ("disp_usih(46)", _IDLE, "hydro plant"),
        ("ger_conjh(46,1)", _IDLE, "hydro plant"),
        ("ger_conjh(67,1)", _ABSENT, "hydro plant"),
        ("ger_conjh(66,3)", _ABSENT, "machine set"),
        ("ger_conjh(261,1)", _ABSENT, "machine set"),
        ("ger_conjh(285,1)", _SHARED_BUS, "bus of its own"),
        ("ger_conjh(285,2)", _SHARED_BUS, "bus of its own"),
        ("ger_usit(8)", _ABSENT, "thermal plant"),
        ("ger_pee(12)", _ABSENT, "renewable park"),
        ("demanda(2)", _ABSENT, "submarket"),
        ("val_demanda(2)", _ABSENT, "submarket"),
        ("ener_comerc(9)", _ABSENT, "contract"),
        ("ener_interc(3, 9)", _ABSENT, "submarket"),
        ("ener_interc(9, 1)", _ABSENT, "submarket"),
        ("ener_interc(1, 6)", _NO_LINE, "line"),
        ("ener_interc(6, 6)", _NO_LINE, "line"),
    ],
)
def test_a_term_outside_the_case_is_an_outside_hit(
    source: str, cause: OutsideTerm, missing: str
) -> None:
    assert _translated(source) == OutsideHit(
        render(_source_call(source)), cause, missing
    )


@pytest.mark.parametrize("source", ["ener_interc(3, 1)", "ener_interc(1, 3)"])
def test_a_pair_joined_by_more_than_one_line_is_not_converted_yet(source: str) -> None:
    parallel = replace(_TABLES, parallel_lines=frozenset({(0, 2)}))

    with pytest.raises(UnsupportedSourceError) as caught:
        _translated(source, parallel)

    assert str(caught.value) == (
        f"{_CONTEXT}: {render(_source_call(source))}: more than one line of the "
        "case joins the two submarkets, so the term is not converted yet"
    )


def test_a_pair_joined_by_one_line_is_converted_beside_a_parallel_pair() -> None:
    parallel = replace(
        _TABLES, lines=frozenset({(0, 2), (2, 4)}), parallel_lines=frozenset({(2, 4)})
    )

    assert _translate("ener_interc(3, 1)", parallel) == (
        "line_flow(source_bus=2, target_bus=0)"
    )


@pytest.mark.parametrize(
    ("source", "form"),
    [
        ("ener_interc(1)", "ener_interc(from, to)"),
        ("ener_interc(1,3,2)", "ener_interc(from, to)"),
        ("ger_conjh(66)", "ger_conjh(plant, machine_set)"),
        ("ger_conjh(66,1,2,3)", "ger_conjh(plant, machine_set)"),
        ("ger_conjh(66,x)", "ger_conjh(plant, machine_set)"),
        ("ger_usih(1.5)", "ger_usih(code)"),
        ("ger_usih(x)", "ger_usih(code)"),
        ("ger_usih(-1)", "ger_usih(code)"),
        ("ger_usih(1E2)", "ger_usih(code)"),
        ("ger_usih()", "ger_usih(code)"),
        ("ger_usih(261,1,2)", "ger_usih(code)"),
        ("ger_usih(261,k)", "ger_usih(code)"),
        ("ger_usih(261,-1)", "ger_usih(code)"),
        ("ener_comerc()", "ener_comerc(contract)"),
        ("ener_comerc(4,1,2)", "ener_comerc(contract)"),
        ("demanda_sin(1,2)", "demanda_sin()"),
        ("demanda_sin(k)", "demanda_sin()"),
        ("val_demanda_sin(1,2)", "val_demanda_sin()"),
        ("val_demanda_sin(k)", "val_demanda_sin()"),
        ("demanda()", "demanda(code)"),
        ("demanda(1.5)", "demanda(code)"),
        ("val_demanda(x)", "val_demanda(code)"),
    ],
)
def test_malformed_calls_fail(source: str, form: str) -> None:
    with pytest.raises(MalformedElectricalExpression) as caught:
        _translate(source)

    message = str(caught.value)
    assert message.startswith(f"{_CONTEXT}: {render(_source_call(source))}: ")
    assert message.endswith(f"; expected {form}")


@pytest.mark.parametrize("source", ["foo(1)", "hydro_generation(14)"])
def test_an_unknown_function_is_malformed(source: str) -> None:
    name = _source_call(source).name

    with pytest.raises(MalformedElectricalExpression) as caught:
        _translate(source)

    assert str(caught.value).startswith(f"{_CONTEXT}: {source}: ")
    assert repr(name) in str(caught.value)


def test_names_and_references_translate_through_the_scope() -> None:
    scope = _Scope(expressions=frozenset({"FNESE"}), aliases=frozenset({"C_AM_cMMGD"}))
    lhs = "val_demanda(1) - 2 * re(701) - FNESE"
    rhs = "se(demanda_sin <= 82000, carga_ande() + peq_SE_PCHgd_SE, C_AM_cMMGD)"

    assert _translator(scope).relation(lhs, "<=", rhs, context=_CONTEXT).text == (
        "bus_load_value(0) - 2 * @restriction_701_formula - @expression_FNESE <= "
        f"if({_SYSTEM_LOAD} <= 82000, @data_carga_ande + @data_peq_SE_PCHgd_SE, "
        "@alias_C_AM_cMMGD)"
    )
    assert scope.references == [
        (701, f"{_CONTEXT}: electrical expression {lhs!r}: re(701)")
    ]


_NOT_A_REFERENCE = "expected re(code), one non-negative integer restriction code"


@pytest.mark.parametrize(
    ("translate", "error", "message"),
    [
        (
            lambda t: t.formula("ZZTOP + ger_usih(285)", context=_CONTEXT),
            MalformedElectricalExpression,
            "electrical expression 'ZZTOP + ger_usih(285)': unknown name 'ZZTOP'; "
            "it is not a declared expression or alias, a load term or a data term",
        ),
        (
            lambda t: t.condition("foo(1) > 2", context=_CONTEXT),
            MalformedElectricalExpression,
            "electrical expression 'foo(1) > 2': foo(1): unknown function 'foo'",
        ),
        (
            lambda t: t.formula("re(4.5)", context=_CONTEXT),
            MalformedElectricalExpression,
            f"electrical expression 're(4.5)': re(4.5): {_NOT_A_REFERENCE}",
        ),
        (
            lambda t: t.formula("re(402, 1)", context=_CONTEXT),
            MalformedElectricalExpression,
            f"electrical expression 're(402, 1)': re(402, 1): {_NOT_A_REFERENCE}",
        ),
        (
            lambda t: t.formula("carga_ande(1)", context=_CONTEXT),
            MalformedElectricalExpression,
            "electrical expression 'carga_ande(1)': carga_ande(1): data term "
            "carga_ande takes no arguments",
        ),
        (
            lambda t: t.formula("2 * peq_A_SE(1)", context=_CONTEXT),
            MalformedElectricalExpression,
            "electrical expression '2 * peq_A_SE(1)': peq_A_SE(1): data term "
            "peq_A_SE takes no arguments",
        ),
        (
            lambda t: t.relation("x", "=", "1", context=_CONTEXT),
            MalformedElectricalExpression,
            "operator '=' is not one of <=, >=, ==",
        ),
        (
            lambda t: t.formula("(1", context=_CONTEXT),
            MalformedElectricalExpression,
            "electrical expression '(1', position 0: '(' is never closed",
        ),
    ],
)
def test_untranslatable_constructs_fail_naming_the_context(
    translate: Callable[[Translator], Translation],
    error: type[ValueError],
    message: str,
) -> None:
    with pytest.raises(ValueError) as caught:
        translate(_translator())

    assert type(caught.value) is error
    assert str(caught.value) == f"{_CONTEXT}: {message}"


def test_conditions_write_the_connectives_as_and_or() -> None:
    rule = "82000 < demanda_sin & demanda_sin <=95000 | val_demanda(3) > 1"

    translated = _translator().condition(rule, context="activation rule 1")

    assert (
        translated.text == f"82000 < {_SYSTEM_LOAD} and {_SYSTEM_LOAD} <= 95000 or "
        "bus_load_value(2) > 1"
    )


def test_and_binds_tighter_than_or_in_the_translated_tree() -> None:
    source = "val_demanda(1) > 0 | val_demanda(3) > 1 & val_demanda(6) > 2"

    translated = _translator().condition(source, context="activation rule 1")

    assert translated.text == (
        "bus_load_value(0) > 0 or bus_load_value(2) > 1 and bus_load_value(4) > 2"
    )
    assert "&" not in translated.text
    assert "|" not in translated.text


def test_a_se_condition_writes_and_or_too() -> None:
    translated = _translator().formula(
        "se(val_demanda(1) > 0 & val_demanda(3) > 1 | val_demanda(6) > 2, 1, 0)",
        context=_CONTEXT,
    )

    assert translated.text == (
        "if(bus_load_value(0) > 0 and bus_load_value(2) > 1 or "
        "bus_load_value(4) > 2, 1, 0)"
    )


def test_bare_load_names_are_the_load_terms() -> None:
    translator = _translator()

    assert (
        translator.condition(
            "demanda_sin - 2 * val_demanda_sin > 0", context="activation rule 1"
        ).text
        == f"{_SYSTEM_LOAD} - 2 * {_SYSTEM_LOAD} > 0"
    )


def test_a_declared_name_shadows_a_load_term() -> None:
    scope = _Scope(
        expressions=frozenset({"demanda_sin"}), aliases=frozenset({"val_demanda_sin"})
    )

    assert (
        _translator(scope)
        .formula("demanda_sin - val_demanda_sin", context=_CONTEXT)
        .text
        == "@expression_demanda_sin - @alias_val_demanda_sin"
    )


@pytest.mark.parametrize(
    ("submarkets", "source", "neutral"),
    [
        ({1: 0, 4: 1}, "val_demanda_sin()", "(bus_load_value(0) + bus_load_value(1))"),
        (
            {9: 0, 1: 2, 6: 1},
            "val_demanda_sin()",
            "(bus_load_value(0) + bus_load_value(1) + bus_load_value(2))",
        ),
        ({1: 0}, "val_demanda_sin()", "bus_load_value(0)"),
        (
            {1: 0, 4: 1, 6: 1},
            "val_demanda_sin()",
            "(bus_load_value(0) + bus_load_value(1))",
        ),
    ],
)
def test_system_load_is_the_sum_of_every_bus(
    submarkets: dict[int, int], source: str, neutral: str
) -> None:
    tables = EntityTables({"submarkets": submarkets}, {}, {}, frozenset(), {}, {})

    assert _translate(source, tables) == neutral


def test_load_terms_in_a_condition_read_the_value() -> None:
    rule = (
        "demanda_sin > 1 & demanda_sin() < 3 | "
        "demanda(6) <= val_demanda_sin & demanda(1) > 0"
    )
    translator = _translator()

    assert translator.condition(rule, context="activation rule 1").text == (
        f"{_SYSTEM_LOAD} > 1 and {_SYSTEM_LOAD} < 3 or bus_load_value(4) <= "
        f"{_SYSTEM_LOAD} and bus_load_value(0) > 0"
    )
    assert (
        translator.formula("se(demanda(3) > demanda_sin, 1, 0)", context=_CONTEXT).text
        == f"if(bus_load_value(2) > {_SYSTEM_LOAD}, 1, 0)"
    )
    assert (
        translator.relation(
            "ger_usih(285)",
            "<=",
            "se(se(demanda(1) > 0, demanda_sin, 0) > 5, 800, 600)",
            context=_CONTEXT,
        ).text
        == f"hydro_generation(20) <= if(if(bus_load_value(0) > 0, {_SYSTEM_LOAD}, "
        "0) > 5, 800, 600)"
    )


@pytest.mark.parametrize(
    ("translate", "text", "load_terms"),
    [
        (
            lambda t: t.formula("2 * demanda(1)", context=_CONTEXT),
            "2 * bus_load_value(0)",
            ("demanda(1)",),
        ),
        (
            lambda t: t.formula("demanda_sin - 1", context=_CONTEXT),
            f"{_SYSTEM_LOAD} - 1",
            ("demanda_sin",),
        ),
        (
            lambda t: t.relation(
                "ger_usih(285)", "<=", "0.1*demanda_sin()", context=_CONTEXT
            ),
            f"hydro_generation(20) <= 0.1 * {_SYSTEM_LOAD}",
            ("demanda_sin()",),
        ),
        (
            lambda t: t.relation(
                "demanda(3) + demanda(1)",
                ">=",
                "demanda(1) - demanda(3)",
                context=_CONTEXT,
            ),
            "bus_load_value(2) + bus_load_value(0) >= bus_load_value(0) - "
            "bus_load_value(2)",
            ("demanda(3)", "demanda(1)"),
        ),
        (
            lambda t: t.formula(
                "se(val_demanda_sin > 1, demanda(1), 0)", context=_CONTEXT
            ),
            f"if({_SYSTEM_LOAD} > 1, bus_load_value(0), 0)",
            ("demanda(1)",),
        ),
        (
            lambda t: t.formula("demanda(9) + demanda(1)", context=_CONTEXT),
            "0 + bus_load_value(0)",
            ("demanda(1)",),
        ),
        (
            lambda t: t.formula("se(demanda(1) > 0, 1, 0)", context=_CONTEXT),
            "if(bus_load_value(0) > 0, 1, 0)",
            (),
        ),
        (
            lambda t: t.condition(
                "demanda(1) > demanda_sin", context="activation rule 1"
            ),
            f"bus_load_value(0) > {_SYSTEM_LOAD}",
            (),
        ),
    ],
)
def test_a_load_as_an_lp_term_reads_the_value_and_is_listed_outside_a_condition(
    translate: Callable[[Translator], Translation],
    text: str,
    load_terms: tuple[str, ...],
) -> None:
    translated = translate(_translator())

    assert (translated.text, translated.load_terms) == (text, load_terms)


def test_a_cited_expression_lists_its_load_terms_only_outside_a_condition() -> None:
    scope = _Scope(
        expressions=frozenset({"E", "F", "G"}),
        bodies={
            "expression_E": "demanda(1) + se(G > 0, F, 0)",
            "expression_F": "demanda_sin",
            "expression_G": "demanda(3)",
        },
    )
    translator = _translator(scope)

    relation = translator.relation(
        "demanda(6) + E", "<=", "demanda(1)", context=_CONTEXT
    )
    guarded = translator.formula("se(E > 0, 1, 0)", context=_CONTEXT)
    rule = translator.condition("F + G > 0", context="activation rule 1")

    assert relation.load_terms == ("demanda(6)", "demanda(1)", "demanda_sin")
    assert guarded.load_terms == ()
    assert rule.load_terms == ()


def test_the_load_term_warning_lists_each_constraint_and_term_once() -> None:
    diagnostic = load_term_diagnostic(
        "decomp-electrical-demand-in-cmo",
        [(405, "demanda_sin"), (101, "demanda(1)"), (405, "demanda_sin")],
        source="the LIBS electrical file",
    )

    assert diagnostic.code == "decomp-electrical-demand-in-cmo"
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.category == "Special constraints"
    assert (
        diagnostic.title == "Electric constraint demand terms left out of the CMO (2)"
    )
    assert diagnostic.table is not None
    assert diagnostic.table.columns == ["Constraint", "Term"]
    assert diagnostic.table.rows == [[101, "demanda(1)"], [405, "demanda_sin"]]
    assert diagnostic.remediation == (
        "If the constraint's multiplier should not count in the CMO, write the "
        "term as val_demanda or val_demanda_sin in the LIBS electrical file."
    )


def test_val_demanda_sin_is_the_sum_in_an_expression() -> None:
    translator = _translator()

    assert (
        translator.formula(
            "0.1*val_demanda_sin - val_demanda_sin()", context=_CONTEXT
        ).text
        == f"0.1 * {_SYSTEM_LOAD} - {_SYSTEM_LOAD}"
    )
    assert (
        translator.relation(
            "ger_usih(285)",
            "<=",
            "se(val_demanda_sin > 9, val_demanda_sin(), 0)",
            context=_CONTEXT,
        ).text
        == f"hydro_generation(20) <= if({_SYSTEM_LOAD} > 9, {_SYSTEM_LOAD}, 0)"
    )


def test_an_outside_term_is_written_as_zero_and_listed() -> None:
    translated = _translator().formula(
        "ger_usih(261) + 2 * ger_usih(46) - ener_interc(1, 6)", context=_CONTEXT
    )

    assert translated == Translation(
        "hydro_generation(14) + 2 * 0 - 0",
        (
            OutsideHit("ger_usih(46)", _IDLE, "hydro plant"),
            OutsideHit("ener_interc(1, 6)", _NO_LINE, "line"),
        ),
        has_lp_term=True,
        load_terms=(),
    )
    assert not translated.drops_constraint


def test_an_absent_code_drops_the_constraint() -> None:
    translated = _translator().relation(
        "ger_usih(261)", "<=", "val_demanda(2)", context=_CONTEXT
    )

    assert translated.text == "hydro_generation(14) <= 0"
    assert translated.outside == (OutsideHit("val_demanda(2)", _ABSENT, "submarket"),)
    assert translated.drops_constraint


def test_each_outside_term_is_listed_once_in_the_order_first_reached() -> None:
    scope = _Scope(
        expressions=frozenset({"E", "F"}),
        bodies={
            "expression_E": "ger_usih(999) + F + ger_usih(46)",
            "expression_F": "ger_usih(46) + ener_interc(1, 6) + E",
        },
    )

    translated = _translator(scope).relation(
        "ger_usih(46) + E", "<=", "F + ger_usih(46)", context=_CONTEXT
    )

    assert translated.outside == (
        OutsideHit("ger_usih(46)", _IDLE, "hydro plant"),
        OutsideHit("ger_usih(999)", _ABSENT, "hydro plant"),
        OutsideHit("ener_interc(1, 6)", _NO_LINE, "line"),
    )


def test_a_condition_lists_its_outside_terms() -> None:
    translated = _translator().condition(
        "val_demanda(2) > 0 & disp_usih(46) > 1", context="activation rule 1"
    )

    assert translated.text == "0 > 0 and 0 > 1"
    assert translated.outside == (
        OutsideHit("val_demanda(2)", _ABSENT, "submarket"),
        OutsideHit("disp_usih(46)", _IDLE, "hydro plant"),
    )


@pytest.mark.parametrize(
    ("text", "has_lp_term"),
    [
        ("ger_usih(261)", True),
        ("ener_interc(3, 1)", True),
        ("0 * ger_usih(261)", True),
        ("ger_usih(46) + 1", False),
        ("2 * val_demanda(1) - val_demanda_sin", False),
        ("disp_usih(261)", False),
        ("se(val_demanda(1) > 0, 1, 2)", False),
        ("se(ger_usih(261) > 0, 1, 2) + ger_usih(999)", False),
        ("se(val_demanda(1) > 0, ger_usih(261), ger_usih(261) + 1)", True),
        ("se(val_demanda(1) > 0, ger_usih(46), 0)", False),
        ("2 * E", True),
        ("F", False),
        ("G", False),
    ],
)
def test_an_lp_term_is_a_call_other_than_data_through_the_cited_expressions(
    text: str, *, has_lp_term: bool
) -> None:
    scope = _Scope(
        expressions=frozenset({"E", "F", "G"}),
        bodies={
            "expression_E": "F + ger_usih(285)",
            "expression_F": "ger_usih(46) + G",
            "expression_G": "val_demanda(1) * 2",
        },
    )

    assert _translator(scope).formula(text, context=_CONTEXT).has_lp_term is has_lp_term


# A flow formula reads hydro and pumping flows: plants 1, 2 and 7 map to ids 0,
# 1 and 3, and pumping station 7 to id 2.
_FLOW_CONTEXT = "restricao-vazao.csv: RHQ 4 formula"

_FLOW_TABLES = EntityTables(
    code_map={"hydros": {1: 0, 2: 1, 7: 3}, "pumping_stations": {7: 2}},
    machine_sets={},
    contract_kinds={},
    lines=frozenset(),
    idle={},
)


def _flow(text: str) -> Translation:
    return translate_flow_formula(text, _FLOW_TABLES, context=_FLOW_CONTEXT)


@pytest.mark.parametrize(
    ("source", "neutral"),
    [
        ("qtur(7)", "hydro_turbined(3)"),
        ("qver(7)", "hydro_spillage(3)"),
        ("qdef(7)", "hydro_outflow(3)"),
        ("qdes(7)", "hydro_diversion(3)"),
        ("qbom(7)", "pumping_flow(2)"),
    ],
)
def test_each_flow_term_becomes_its_hydro_or_pumping_variable(
    source: str, neutral: str
) -> None:
    assert _flow(source) == Translation(neutral, (), has_lp_term=True, load_terms=())


def test_every_flow_variable_is_one_novomodelo_reads() -> None:
    assert {rule.neutral for rule in FLOW_TERMS.values()} <= SUPPORTED_KINDS


@pytest.mark.parametrize(
    ("source", "neutral"),
    [
        (
            "3qtur(1) + 1.5qver(2)",
            "3 * hydro_turbined(0) + 1.5 * hydro_spillage(1)",
        ),
        ("2 qdef(1) - qdes(2)", "2 * hydro_outflow(0) - hydro_diversion(1)"),
        (
            "-(qdef(1) + qbom(7)) / 2",
            "-(hydro_outflow(0) + pumping_flow(2)) / 2",
        ),
        ("qdef(1) * 0.5 + 10", "hydro_outflow(0) * 0.5 + 10"),
    ],
)
def test_a_flow_formula_is_a_linear_combination_of_its_terms(
    source: str, neutral: str
) -> None:
    translated = _flow(source)

    assert translated.text == neutral
    assert translated.outside == ()
    assert translated.load_terms == ()
    assert translated.not_converted == ()


def test_a_flow_formula_without_a_term_has_no_lp_term() -> None:
    assert not _flow("2 + 3").has_lp_term


def test_the_flow_terms_are_not_electrical_terms() -> None:
    with pytest.raises(MalformedElectricalExpression, match="unknown function 'qdef'"):
        _translated("qdef(7)")


@pytest.mark.parametrize(
    "construct",
    [
        "ger_usih(1)",
        "foo(3)",
        "demanda_sin()",
        "val_demanda(1)",
        "re(4)",
        "se(qdef(1) > 3, 1, 2)",
        "carga_ande",
    ],
)
def test_a_construct_that_is_no_flow_term_is_refused_naming_it(
    construct: str,
) -> None:
    with pytest.raises(MalformedElectricalExpression) as err:
        _flow(f"2 * qdef(1) + {construct}")

    message = str(err.value)
    assert message.startswith(_FLOW_CONTEXT)
    assert f": {construct} " in message


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("qdef(1) * qdef(2)", "not linear"),
        ("qdef(1) / qdef(2)", "not linear"),
        ("qdef(1.5)", "expected qdef(code)"),
        ("qdef(1, 2)", "expected qdef(code)"),
        ("qdef()", "expected qdef(code)"),
        ("qdef(", "expected an operand"),
    ],
)
def test_a_malformed_flow_formula_is_refused_naming_the_context(
    text: str, problem: str
) -> None:
    with pytest.raises(MalformedElectricalExpression) as err:
        _flow(text)

    message = str(err.value)
    assert message.startswith(_FLOW_CONTEXT)
    assert problem in message


def test_a_flow_term_on_an_absent_entity_is_written_as_zero_and_drops_the_constraint() -> (
    None
):
    translated = _flow("qdef(999) + qdef(7)")

    assert translated.text == "0 + hydro_outflow(3)"
    assert translated.outside == (OutsideHit("qdef(999)", _ABSENT, "hydro plant"),)
    assert translated.drops_constraint
    assert translated.has_lp_term


def test_a_pumping_term_on_an_absent_station_names_the_station() -> None:
    translated = _flow("qbom(9)")

    assert translated.outside == (OutsideHit("qbom(9)", _ABSENT, "pumping station"),)
    assert translated.drops_constraint
    assert not translated.has_lp_term


def test_a_flow_term_outside_the_case_is_listed_once_in_the_order_first_reached() -> (
    None
):
    translated = _flow("qdef(999) + qbom(9) + 2qdef(999) + qtur(1)")

    assert [hit.term for hit in translated.outside] == ["qdef(999)", "qbom(9)"]
