"""Tier-1 tests for the refusal of a ``se`` whose branches novomodelo cannot
select between, and of a text that is not linear, through the translator,
against a fake scope and synthetic entity tables.

The DECOMP model as the scope is covered in
``tests/decomp/test_electrical_generic_outputs.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pytest

from novomodelo_bridge.core.electrical_language import (
    MalformedElectricalExpression,
    Node,
    Param,
)
from novomodelo_bridge.core.electrical_translate import (
    EntityTables,
    NamedText,
    Translator,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

_CONTEXT = "restriction 405"

# Plant 46 generates nothing.
_TABLES = EntityTables(
    code_map={"hydros": {261: 14, 285: 20}, "submarkets": {1: 0, 3: 2}},
    machine_sets={},
    contract_kinds={},
    lines=frozenset(),
    idle={"hydros": frozenset({46})},
    ambiguous={},
)

_DIFFER = (
    "the branches of the se write different LP terms or give an LP term different "
    "coefficients; novomodelo accepts a se whose branches differ only in "
    "constants and data"
)


@dataclass
class _Scope:
    """Reads a declared name or a data term as ``@name`` and ``re(R)`` as
    ``@restriction_<R>_formula``; a name ``bodies`` holds is a named
    expression, and every other one a parameter."""

    expressions: frozenset[str] = frozenset()
    aliases: frozenset[str] = frozenset()
    bodies: dict[str, NamedText] = field(default_factory=dict)

    def is_expression(self, name: str) -> bool:
        return name in self.expressions

    def is_alias(self, name: str) -> bool:
        return name in self.aliases

    def expression(self, name: str) -> Node:
        return Param(name)

    def alias(self, name: str) -> Node:
        return Param(name)

    def data(self, name: str) -> Node:
        return Param(name)

    def reference(self, code: int, where: str) -> Node:
        return Param(f"restriction_{code}_formula")

    def body(self, name: str) -> NamedText | None:
        return self.bodies.get(name)


def _formula(text: str, scope: _Scope | None = None) -> str:
    return Translator(scope or _Scope(), _TABLES).formula(text, context=_CONTEXT).text


def _se(then: str, otherwise: str) -> str:
    return f"se(demanda(1) > 0, {then}, {otherwise})"


_X = "ger_usih(261)"
_Y = "ger_usih(285)"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(_se(f"2 * {_X} + 100", f"2 * {_X}"), id="constants-differ"),
        pytest.param(_se(f"{_X} + 1", f"{_X} + 2"), id="constants-of-a-unit-term"),
        pytest.param(_se(_X, f"1 * {_X}"), id="unit-coefficient-written-or-not"),
        pytest.param(_se(f"-{_X}", f"-1 * {_X}"), id="negated-unit"),
        pytest.param(_se(f"{_X} + {_X}", f"2 * {_X}"), id="a-repeated-term-folds"),
        pytest.param(_se(f"2 * 3 * {_X}", f"6 * {_X}"), id="numbers-fold"),
        pytest.param(
            _se(f"0.1 * (0.2 * {_X})", f"0.1 * 0.2 * {_X}"),
            id="numbers-fold-in-the-same-order",
        ),
        pytest.param(_se(f"{_X} - {_Y}", f"{_X} + -{_Y}"), id="a-subtracted-term"),
        pytest.param(_se(f"0 * {_X} + 1", f"0 * {_X}"), id="a-zero-term-in-both"),
        pytest.param(_se(f"-0 * {_X}", f"0 * {_X}"), id="signed-zeros-are-equal"),
        pytest.param(
            _se(f"({_X} + 3) / 2", f"0.5 * {_X} + 1.5"), id="a-divided-branch"
        ),
        pytest.param(
            _se(f"val_demanda(1) * {_X}", f"val_demanda(1) * {_X}"),
            id="the-same-data-coefficient",
        ),
        pytest.param(f"{_X} + {_se('1', '2')}", id="a-constant-se"),
        pytest.param(f"{_X} + 2 * {_se('2', '3')}", id="a-scaled-constant-se"),
        pytest.param(_se(_se(f"{_X} + 1", f"{_X} + 2"), _X), id="a-se-in-a-branch"),
    ],
)
def test_a_se_whose_branches_differ_in_constants_and_data_converts(text: str) -> None:
    assert _formula(text).count("if(") == text.count("se(")


_PRODUCT = "a product of two LP terms is not linear"
_DIVISION = "a division by an expression that reads an LP term is not linear"
_BY_ZERO = "a division by zero"
_NOT_FINITE = "evaluates to a value that is not finite"


@pytest.mark.parametrize(
    ("text", "cited", "problem"),
    [
        pytest.param(f"{_X} * {_Y}", None, _PRODUCT, id="a-product-of-lp-terms"),
        pytest.param(
            f"1 + 2 * {_X} * ({_Y} + 1)",
            f"2 * {_X} * ({_Y} + 1)",
            _PRODUCT,
            id="a-product-in-a-sum",
        ),
        pytest.param(f"0 * {_X} * {_Y}", None, _PRODUCT, id="a-zero-term-is-a-term"),
        pytest.param(f"2 / {_X}", None, _DIVISION, id="a-division-by-an-lp-term"),
        pytest.param(f"{_X} / ({_Y} + 1)", None, _DIVISION, id="a-division-by-a-sum"),
        pytest.param(f"{_X} / 0", None, _BY_ZERO, id="a-division-by-zero"),
        pytest.param(f"{_X} / (2 - 2)", None, _BY_ZERO, id="a-folded-zero"),
        pytest.param(f"{_X} / -0", None, _BY_ZERO, id="a-signed-zero"),
        pytest.param(f"A / 0 + {_X}", "A / 0", _BY_ZERO, id="a-parameter-over-zero"),
        pytest.param(
            f"1E+308 * 10 * {_X}", "1E+308 * 10", _NOT_FINITE, id="a-fold-past-finite"
        ),
        pytest.param(
            f"1E+308 * (1E+308 * {_X})",
            None,
            _NOT_FINITE,
            id="a-coefficient-past-finite",
        ),
        pytest.param(
            f"1E+308 * {_X} + 1E+308 * {_X}",
            None,
            _NOT_FINITE,
            id="coefficients-that-sum-past-finite",
        ),
        pytest.param(
            f"{_X} - 1E+308 - 1E+308", None, _NOT_FINITE, id="a-constant-past-finite"
        ),
        pytest.param(
            f"1E+999 * {_X}", "1E+999", "a number that is not finite", id="a-number"
        ),
        pytest.param(
            _se(f"{_X} * {_Y}", _X),
            f"{_X} * {_Y}",
            _PRODUCT,
            id="a-product-in-a-branch",
        ),
        pytest.param(
            _se(f"{_X} / 0", f"2 * {_X}"), f"{_X} / 0", _BY_ZERO, id="zero-in-a-branch"
        ),
        pytest.param(
            _se(f"1E+308 * 10 * {_X}", _X),
            "1E+308 * 10",
            _NOT_FINITE,
            id="past-finite-in-a-branch",
        ),
        pytest.param(
            f"se(val_demanda(1) / 0 > 1, 1, 2) + {_X}",
            "val_demanda(1) / 0",
            _BY_ZERO,
            id="zero-in-a-condition",
        ),
        pytest.param(
            f"{_se(_X, '0')} * {_Y}", None, _PRODUCT, id="a-se-that-writes-an-lp-term"
        ),
        pytest.param(
            f"{_se(_X, f'2 * {_X}')} + {_X} * {_Y}",
            f"{_X} * {_Y}",
            _PRODUCT,
            id="before-the-branches-are-compared",
        ),
    ],
)
def test_a_text_that_is_not_linear_is_malformed(
    text: str, cited: str | None, problem: str
) -> None:
    message = f"{_CONTEXT}: electrical expression {text!r}: {cited or text}: {problem}"

    with pytest.raises(MalformedElectricalExpression, match=f"^{re.escape(message)}$"):
        _formula(text, _Scope(aliases=frozenset({"A"})))


@pytest.mark.parametrize(
    ("text", "body", "cited", "problem"),
    [
        pytest.param(f"E * {_X}", _Y, f"E * {_X}", _PRODUCT, id="a-product"),
        pytest.param(f"{_X} / E", f"{_Y} + 1", f"{_X} / E", _DIVISION, id="a-division"),
        pytest.param(
            f"E + {_Y}",
            f"{_X} * {_X}",
            f"{_X} * {_X}, in expression E",
            _PRODUCT,
            id="a-product-in-it",
        ),
        pytest.param(
            f"E + {_Y}",
            f"{_X} / 0",
            f"{_X} / 0, in expression E",
            _BY_ZERO,
            id="zero-in-it",
        ),
        pytest.param(
            "1E+308 * E", f"1E+308 * {_X}", "1E+308 * E", _NOT_FINITE, id="past-finite"
        ),
    ],
)
def test_a_text_that_is_not_linear_through_an_expression_is_malformed(
    text: str, body: str, cited: str, problem: str
) -> None:
    scope = _Scope(
        expressions=frozenset({"E"}), bodies={"E": NamedText(body, "expression E")}
    )
    message = f"{_CONTEXT}: electrical expression {text!r}: {cited}: {problem}"

    with pytest.raises(MalformedElectricalExpression, match=f"^{re.escape(message)}$"):
        _formula(text, scope)


@pytest.mark.parametrize(
    ("text", "converted"),
    [
        pytest.param(f"2 * 3 * {_X}", "2 * 3 * hydro_generation(14)", id="numbers"),
        pytest.param(
            f"val_demanda(1) * val_demanda(3) * {_X}",
            "bus_load_value(0) * bus_load_value(2) * hydro_generation(14)",
            id="data",
        ),
        pytest.param(f"0 * {_X}", "0 * hydro_generation(14)", id="a-zero-coefficient"),
        pytest.param(
            f"{_X} / val_demanda(1)",
            "hydro_generation(14) / bus_load_value(0)",
            id="a-data-divisor",
        ),
        pytest.param(
            f"{_X} / (A - A)",
            "hydro_generation(14) / (@A - @A)",
            id="a-parameter-divisor-left-to-its-values",
        ),
        pytest.param(
            f"1E+308 * {_X} + 1E+308",
            "1E+308 * hydro_generation(14) + 1E+308",
            id="large-finite-numbers",
        ),
    ],
)
def test_a_product_or_a_division_novomodelo_accepts_converts(
    text: str, converted: str
) -> None:
    assert _formula(text, _Scope(aliases=frozenset({"A"}))) == converted


@pytest.mark.parametrize(
    ("rule", "cited", "problem"),
    [
        pytest.param(
            "val_demanda(1) / 0 > 1", "val_demanda(1) / 0", _BY_ZERO, id="zero"
        ),
        pytest.param(
            "val_demanda(1) > 1E+308 * 10", "1E+308 * 10", _NOT_FINITE, id="past-finite"
        ),
        pytest.param(
            "val_demanda(1) > 1 & A / (1 - 1) > 0",
            "A / (1 - 1)",
            _BY_ZERO,
            id="in-the-second-comparison",
        ),
        pytest.param(
            "val_demanda(1) > 1 | A / (1 - 1) > 0",
            "A / (1 - 1)",
            _BY_ZERO,
            id="after-an-or",
        ),
    ],
)
def test_an_activation_rule_that_divides_by_zero_is_malformed(
    rule: str, cited: str, problem: str
) -> None:
    translator = Translator(_Scope(aliases=frozenset({"A"})), _TABLES)
    message = f"activation rule 3: electrical expression {rule!r}: {cited}: {problem}"

    with pytest.raises(MalformedElectricalExpression, match=f"^{re.escape(message)}$"):
        translator.condition(rule, context="activation rule 3")
    assert translator.condition("val_demanda(1) / A > 1", context="activation rule 3")


_AVAILABILITY_SCALES = (
    "novomodelo does not accept a plant's availability (hydro_availability) as the "
    "coefficient of an LP term"
)


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        pytest.param(f"disp_usih(261) * {_X}", None, id="a-product"),
        pytest.param(f"{_X} / disp_usih(261)", None, id="a-division"),
        pytest.param(
            f"{_Y} + 2 * disp_usih(261) * {_X}",
            f"2 * disp_usih(261) * {_X}",
            id="a-scaled-availability",
        ),
        pytest.param(f"CAP * {_X}", None, id="an-expression-of-it"),
        pytest.param(
            f"disp_usih(261) * {_se('2', '3')} * {_X}",
            None,
            id="before-a-se-that-scales",
        ),
    ],
)
def test_an_availability_that_scales_an_lp_term_is_not_converted(
    text: str, cited: str | None
) -> None:
    scope = _Scope(
        expressions=frozenset({"CAP"}),
        bodies={"CAP": NamedText("disp_usih(261)", "expression CAP")},
    )
    message = (
        f"{_CONTEXT}: electrical expression {text!r}: {cited or text}: "
        f"{_AVAILABILITY_SCALES}"
    )

    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(text, scope)


@pytest.mark.parametrize(
    ("text", "converted"),
    [
        pytest.param(
            f"disp_usih(261) + {_X}",
            "hydro_availability(14) + hydro_generation(14)",
            id="a-constant",
        ),
        pytest.param(
            f"2 * disp_usih(261) - {_X}",
            "2 * hydro_availability(14) - hydro_generation(14)",
            id="a-scaled-constant",
        ),
        pytest.param(
            f"val_demanda(1) * {_X}",
            "bus_load_value(0) * hydro_generation(14)",
            id="a-load-that-scales",
        ),
    ],
)
def test_an_availability_beside_an_lp_term_converts(text: str, converted: str) -> None:
    assert _formula(text) == converted


def test_an_availability_in_an_expression_names_it() -> None:
    text = f"E + {_Y}"
    scope = _Scope(
        expressions=frozenset({"E"}),
        bodies={"E": NamedText(f"disp_usih(261) * {_X}", "expression E")},
    )
    message = (
        f"{_CONTEXT}: electrical expression {text!r}: disp_usih(261) * {_X}, in "
        f"expression E: {_AVAILABILITY_SCALES}"
    )

    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(text, scope)


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        pytest.param(_se(_X, f"2 * {_X}"), None, id="a-coefficient"),
        pytest.param(_se(_X, _Y), None, id="another-term"),
        pytest.param(_se(f"0 * {_X}", "0"), None, id="a-zero-term-is-a-term"),
        pytest.param(_se(f"{_X} - {_X}", "0"), None, id="a-cancelled-term-is-a-term"),
        pytest.param(_se(_X, "0"), None, id="a-term-only-in-the-first"),
        pytest.param(_se("0", _X), None, id="a-term-only-in-the-second"),
        pytest.param(_se(f"{_X} + {_Y}", _X), None, id="an-extra-term"),
        pytest.param(_se(f"2 * {_X}", f"3 * {_X}"), None, id="two-coefficients"),
        pytest.param(
            _se(f"0.1 * 0.2 * {_X}", f"0.02 * {_X}"),
            None,
            id="numbers-fold-as-written",
        ),
        pytest.param(
            _se(
                f"0.1 * {_X} + 0.2 * {_X} + 0.3 * {_X}",
                f"0.1 * {_X} + (0.2 * {_X} + 0.3 * {_X})",
            ),
            None,
            id="sums-fold-as-written",
        ),
        pytest.param(_se(f"A * 2 * {_X}", f"2 * A * {_X}"), None, id="no-reordering"),
        pytest.param(_se(f"A * {_X}", f"B * {_X}"), None, id="two-parameters"),
        pytest.param(
            _se(f"val_demanda(1) * {_X}", f"val_demanda(3) * {_X}"),
            None,
            id="two-data-coefficients",
        ),
        pytest.param(f"{_se('2', '3')} * {_X}", _se("2", "3"), id="a-se-scales"),
        pytest.param(
            f"{_X} * (1 + {_se('2', '3')})", _se("2", "3"), id="a-se-in-a-scale"
        ),
        pytest.param(f"{_X} / {_se('2', '3')}", _se("2", "3"), id="a-se-divides"),
        pytest.param(
            _se(_se(_X, f"2 * {_X}"), _X),
            _se(_X, f"2 * {_X}"),
            id="the-se-in-a-branch",
        ),
    ],
)
def test_a_se_whose_branches_differ_in_their_lp_terms_is_refused(
    text: str, cited: str | None
) -> None:
    scope = _Scope(aliases=frozenset({"A", "B"}))
    se = text if cited is None else cited
    message = f"{_CONTEXT}: electrical expression {text!r}: {se}: {_DIFFER}"

    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(text, scope)


def test_a_relation_is_checked_side_by_side() -> None:
    translator = Translator(_Scope(), _TABLES)
    text = _se(_X, f"2 * {_X}")

    with pytest.raises(UnsupportedSourceError, match=re.escape(_DIFFER)):
        translator.relation(text, "<=", "100", context=_CONTEXT)
    assert translator.relation(_X, "<=", _se("100", "200"), context=_CONTEXT).text == (
        "hydro_generation(14) <= if(bus_load_value(0) > 0, 100, 200)"
    )


def test_a_plant_that_generates_nothing_in_one_branch_only_is_refused() -> None:
    text = _se("ger_usih(46)", _X)
    message = f"{_CONTEXT}: electrical expression {text!r}: {text}: {_DIFFER}"

    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(text)
    assert _formula(_se("ger_usih(46) + 1", "ger_usih(46)")).startswith("if(")


def test_branches_are_not_checked_when_an_absent_code_drops_the_constraint() -> None:
    translated = Translator(_Scope(), _TABLES).formula(
        _se("ger_usih(999)", _X), context=_CONTEXT
    )

    assert translated.text == "if(bus_load_value(0) > 0, 0, hydro_generation(14))"
    assert translated.drops_constraint


def test_a_restriction_formula_is_inlined_into_the_branch_that_reads_it() -> None:
    scope = _Scope(
        bodies={"restriction_7_formula": NamedText(_X, "restriction 7 formula")}
    )
    refused = _se("re(7)", f"2 * {_X}")
    message = f"{_CONTEXT}: electrical expression {refused!r}: {refused}: {_DIFFER}"

    assert _formula(_se("re(7) - 5", _X), scope) == (
        "if(bus_load_value(0) > 0, @restriction_7_formula - 5, hydro_generation(14))"
    )
    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(refused, scope)


def test_a_parameter_is_one_value_and_a_named_expression_its_body() -> None:
    text = _se(f"K * {_X}", f"2 * {_X}")
    named = _Scope(
        expressions=frozenset({"K"}), bodies={"K": NamedText("2", "expression K")}
    )

    assert _formula(text, named).startswith("if(")
    with pytest.raises(UnsupportedSourceError, match=re.escape(_DIFFER)):
        _formula(text, _Scope(expressions=frozenset({"K"})))


@pytest.mark.parametrize(
    ("text", "body"),
    [
        pytest.param(f"E * {_X}", _se("2", "3"), id="a-se-that-scales"),
        pytest.param(f"E + {_Y}", _se(_X, _Y), id="a-se-whose-branches-differ"),
    ],
)
def test_a_se_written_in_an_expression_names_it(text: str, body: str) -> None:
    scope = _Scope(
        expressions=frozenset({"E"}), bodies={"E": NamedText(body, "expression E")}
    )
    message = (
        f"{_CONTEXT}: electrical expression {text!r}: {body}, in expression E: "
        f"{_DIFFER}"
    )

    with pytest.raises(UnsupportedSourceError, match=f"^{re.escape(message)}$"):
        _formula(text, scope)


def test_named_expressions_that_cite_each_other_fail() -> None:
    scope = _Scope(
        expressions=frozenset({"E", "F"}),
        bodies={
            "E": NamedText("F + 1", "expression E"),
            "F": NamedText(f"E + {_X}", "expression F"),
        },
    )
    message = (
        f"{_CONTEXT}: electrical expression 'E': electrical expressions form a "
        "cycle: E -> F -> E"
    )

    with pytest.raises(MalformedElectricalExpression, match=f"^{re.escape(message)}$"):
        _formula("E", scope)
