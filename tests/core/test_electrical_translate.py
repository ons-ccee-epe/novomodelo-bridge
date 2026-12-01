"""Tier-1 tests for the translation of the source model's electrical texts into
novomodelo's neutral vocabulary and ids, against a fake scope and synthetic
entity tables.

DECOMP's LIBS model as a translation scope is covered in
``tests/decomp/test_electrical_translate.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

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
    EntityTables,
    NamedText,
    Translator,
    translate_call,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

if TYPE_CHECKING:
    from collections.abc import Callable

_CONTEXT = "restriction 405 formula"

_TABLES = EntityTables(
    code_map={
        "hydros": {261: 14, 66: 3, 285: 20, 287: 21},
        "thermals": {7: 2, 90: 5},
        "ncs_pee": {11: 0},
        "submarkets": {1: 0, 3: 2, 6: 4},
        "contracts": {4: 1, 8: 2},
    },
    machine_sets={66: {1: 0, 2: 1}},
    contract_kinds={1: "import", 2: "export"},
)


def _source_call(text: str) -> Call:
    node = parse_expression(text)
    assert isinstance(node, Call)
    return node


def _translate(
    text: str, tables: EntityTables = _TABLES, *, in_condition: bool = True
) -> str:
    return render(
        translate_call(
            _source_call(text), tables, context=_CONTEXT, in_condition=in_condition
        )
    )


@dataclass
class _Scope:
    """Reads each name as ``@<kind>_<name>``, so a test sees which lookup
    translated it, and records each ``re(R)`` it is asked for. It declares
    no named expression, so every name is one value to the branch check."""

    expressions: frozenset[str] = frozenset()
    aliases: frozenset[str] = frozenset()
    references: list[tuple[int, str]] = field(default_factory=list)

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
        return None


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
        ("ger_conjh(66,2)", "hydro_generation(3, unit_group=1)"),
        ("ger_conjh(66,1)", "hydro_generation(3, unit_group=0)"),
    ],
)
def test_each_source_term_becomes_its_neutral_term(source: str, neutral: str) -> None:
    assert _translate(source) == neutral


def test_pair_and_unit_group_arguments_are_keyword_nodes() -> None:
    line = translate_call(
        _source_call("ener_interc(3,1)"), _TABLES, context=_CONTEXT, in_condition=False
    )
    group = translate_call(
        _source_call("ger_conjh(66,1)"), _TABLES, context=_CONTEXT, in_condition=False
    )

    assert line == Call(
        "line_flow",
        (Keyword("source_bus", Number("2")), Keyword("target_bus", Number("0"))),
    )
    assert group == Call(
        "hydro_generation", (Number("3"), Keyword("unit_group", Number("0")))
    )


@pytest.mark.parametrize(
    ("source", "form", "in_condition"),
    [
        ("ger_usih(261,2)", "ger_usih(code)", False),
        ("ger_usih(261, 1E0)", "ger_usih(code)", False),
        ("ger_usit(90, 1)", "ger_usit(code)", False),
        ("ger_pee(11, 1)", "ger_pee(code)", False),
        ("disp_usih(261, 1)", "disp_usih(code)", False),
        ("val_demanda(1,1)", "val_demanda(code)", False),
        ("ener_comerc(8, 0)", "ener_comerc(contract)", False),
        ("val_demanda_sin(1)", "val_demanda_sin()", False),
        ("val_demanda_sin(03)", "val_demanda_sin()", False),
        ("ger_conjh(66,1,2)", "ger_conjh(plant, machine_set)", False),
        ("ger_conjh(66, 2, 1.0)", "ger_conjh(plant, machine_set)", False),
        ("demanda(1, 2)", "demanda(code)", True),
        ("demanda_sin(2)", "demanda_sin()", True),
    ],
)
def test_a_block_argument_is_refused(
    source: str, form: str, *, in_condition: bool
) -> None:
    with pytest.raises(MalformedElectricalExpression) as caught:
        _translate(source, in_condition=in_condition)

    assert str(caught.value) == (
        f"{_CONTEXT}: {render(_source_call(source))}: wrong number of arguments; "
        f"expected {form}"
    )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("ger_usih(999)", "ger_usih(999): hydro code 999 is not in the converted case"),
        (
            "ener_comerc(5)",
            "ener_comerc(5): contract number 5 is not in the converted case; a "
            "number declared by more than one contract cannot be translated",
        ),
        (
            "ger_conjh(66,3)",
            "ger_conjh(66, 3): hydro plant 66 has no machine set 3 in the "
            "converted case",
        ),
        (
            "ger_conjh(261,1)",
            "ger_conjh(261, 1): hydro plant 261 has no machine set 1 in the "
            "converted case",
        ),
        (
            "ger_conjh(67,1)",
            "ger_conjh(67, 1): hydro code 67 is not in the converted case",
        ),
        ("ger_usit(8)", "ger_usit(8): thermal code 8 is not in the converted case"),
        (
            "ger_pee(12)",
            "ger_pee(12): renewable park code 12 is not in the converted case",
        ),
        ("demanda(2)", "demanda(2): submarket code 2 is not in the converted case"),
        (
            "val_demanda(2)",
            "val_demanda(2): submarket code 2 is not in the converted case",
        ),
        (
            "ener_interc(3, 9)",
            "ener_interc(3, 9): submarket code 9 is not in the converted case",
        ),
    ],
)
def test_unknown_codes_fail_naming_the_context_and_the_call(
    source: str, message: str
) -> None:
    with pytest.raises(UnsupportedSourceError) as caught:
        _translate(source)

    assert str(caught.value) == f"{_CONTEXT}: {message}"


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

    assert _translator(scope).relation(lhs, "<=", rhs, context=_CONTEXT) == (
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
    translate: Callable[[Translator], str], error: type[ValueError], message: str
) -> None:
    with pytest.raises(ValueError) as caught:
        translate(_translator())

    assert type(caught.value) is error
    assert str(caught.value) == f"{_CONTEXT}: {message}"


def test_conditions_keep_their_connectives() -> None:
    rule = "82000 < demanda_sin & demanda_sin <=95000 | val_demanda(3) > 1"

    translated = _translator().condition(rule, context="activation rule 1")

    assert (
        translated == f"82000 < {_SYSTEM_LOAD} & {_SYSTEM_LOAD} <= 95000 | "
        "bus_load_value(2) > 1"
    )


def test_bare_load_names_are_the_load_terms() -> None:
    translator = _translator()

    assert (
        translator.condition(
            "demanda_sin - 2 * val_demanda_sin > 0", context="activation rule 1"
        )
        == f"{_SYSTEM_LOAD} - 2 * {_SYSTEM_LOAD} > 0"
    )


def test_a_declared_name_shadows_a_load_term() -> None:
    scope = _Scope(
        expressions=frozenset({"demanda_sin"}), aliases=frozenset({"val_demanda_sin"})
    )

    assert (
        _translator(scope).formula("demanda_sin - val_demanda_sin", context=_CONTEXT)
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
    tables = EntityTables({"submarkets": submarkets}, {}, {})

    assert _translate(source, tables, in_condition=False) == neutral


def test_load_terms_in_a_condition_read_the_value() -> None:
    rule = (
        "demanda_sin > 1 & demanda_sin() < 3 | "
        "demanda(6) <= val_demanda_sin & demanda(1) > 0"
    )
    translator = _translator()

    assert translator.condition(rule, context="activation rule 1") == (
        f"{_SYSTEM_LOAD} > 1 & {_SYSTEM_LOAD} < 3 | bus_load_value(4) <= "
        f"{_SYSTEM_LOAD} & bus_load_value(0) > 0"
    )
    assert (
        translator.formula("se(demanda(3) > demanda_sin, 1, 0)", context=_CONTEXT)
        == f"if(bus_load_value(2) > {_SYSTEM_LOAD}, 1, 0)"
    )
    assert (
        translator.relation(
            "ger_usih(285)",
            "<=",
            "se(se(demanda(1) > 0, demanda_sin, 0) > 5, 800, 600)",
            context=_CONTEXT,
        )
        == f"hydro_generation(20) <= if(if(bus_load_value(0) > 0, {_SYSTEM_LOAD}, "
        "0) > 5, 800, 600)"
    )


_LP_LOAD = (
    "the load as an LP term is not supported; write val_demanda or "
    "val_demanda_sin to read the load as data"
)


@pytest.mark.parametrize(
    ("translate", "message"),
    [
        (
            lambda t: t.formula("2 * demanda(1)", context="restriction 405"),
            "restriction 405: electrical expression '2 * demanda(1)': "
            f"demanda(1): {_LP_LOAD}",
        ),
        (
            lambda t: t.formula("demanda_sin - 1", context="restriction 405"),
            "restriction 405: electrical expression 'demanda_sin - 1': "
            f"demanda_sin: {_LP_LOAD}",
        ),
        (
            lambda t: t.formula("demanda(9)", context="restriction 405"),
            f"restriction 405: electrical expression 'demanda(9)': demanda(9): "
            f"{_LP_LOAD}",
        ),
        (
            lambda t: t.relation(
                "ger_usih(285)", "<=", "0.1*demanda_sin()", context="restriction 405"
            ),
            "restriction 405: electrical expression '0.1*demanda_sin()': "
            f"demanda_sin(): {_LP_LOAD}",
        ),
        (
            lambda t: t.relation("demanda(1,2)", ">=", "0", context="restriction 405"),
            "restriction 405: electrical expression 'demanda(1,2)': "
            f"demanda(1, 2): {_LP_LOAD}",
        ),
        (
            lambda t: t.formula(
                "se(val_demanda_sin > 1, demanda(1), 0)", context="restriction 405"
            ),
            "restriction 405: electrical expression 'se(val_demanda_sin > 1, "
            f"demanda(1), 0)': demanda(1): {_LP_LOAD}",
        ),
        (
            lambda t: t.relation(
                "ger_usih(285)",
                "<=",
                "se(val_demanda(1) > 1, 0, demanda_sin)",
                context="restriction 405",
            ),
            "restriction 405: electrical expression 'se(val_demanda(1) > 1, 0, "
            f"demanda_sin)': demanda_sin: {_LP_LOAD}",
        ),
    ],
)
def test_load_as_an_lp_term_is_a_conversion_error(
    translate: Callable[[Translator], object], message: str
) -> None:
    with pytest.raises(UnsupportedSourceError) as caught:
        translate(_translator())

    assert str(caught.value) == message


def test_val_demanda_sin_is_the_sum_in_an_expression() -> None:
    translator = _translator()

    assert (
        translator.formula("0.1*val_demanda_sin - val_demanda_sin()", context=_CONTEXT)
        == f"0.1 * {_SYSTEM_LOAD} - {_SYSTEM_LOAD}"
    )
    assert (
        translator.relation(
            "ger_usih(285)",
            "<=",
            "se(val_demanda_sin > 9, val_demanda_sin(), 0)",
            context=_CONTEXT,
        )
        == f"hydro_generation(20) <= if({_SYSTEM_LOAD} > 9, {_SYSTEM_LOAD}, 0)"
    )
