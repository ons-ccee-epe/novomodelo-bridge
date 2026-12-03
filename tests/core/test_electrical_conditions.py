"""Tier-1 tests for the refusal of a condition that reads what novomodelo
reads only outside one, through the translator, against a fake scope and
synthetic entity tables.

The DECOMP model as the scope is covered in
``tests/decomp/test_electrical_generic_outputs.py``, and the NEWAVE file in
``tests/newave/test_constraints.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import pytest

from novomodelo_bridge.core.electrical_language import (
    MalformedElectricalExpression,
    Node,
    Param,
)
from novomodelo_bridge.core.electrical_translate import (
    EntityTables,
    NamedText,
    Translation,
    Translator,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

_CONTEXT = "restriction 405"
_RULE = "activation rule 3"

# Plant 46 generates nothing, and no line joins submarkets 1 and 4.
_TABLES = EntityTables(
    code_map={
        "hydros": {261: 14, 285: 20},
        "thermals": {7: 3},
        "ncs_pee": {11: 5},
        "submarkets": {1: 0, 3: 2, 4: 6},
        "contracts": {4: 8},
    },
    machine_sets={261: {1: 9}},
    contract_kinds={8: "import"},
    lines=frozenset({(0, 2)}),
    idle={"hydros": frozenset({46})},
    ambiguous={},
)

_DECISION = "a condition reads input data only, not a decision variable"
_AVAILABILITY = (
    "novomodelo does not accept a plant's availability (hydro_availability) in a "
    "condition"
)
_SE_IN_RULE = "novomodelo does not accept a se in an activation rule"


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


def _named(**bodies: str) -> _Scope:
    """A scope that declares each of *bodies* as an expression of that text;
    ``A`` is an alias."""
    return _Scope(
        expressions=frozenset(bodies),
        aliases=frozenset({"A"}),
        bodies={
            name: NamedText(text, f"expression {name}") for name, text in bodies.items()
        },
    )


def _formula(text: str, scope: _Scope | None = None) -> Translation:
    return Translator(scope or _Scope(), _TABLES).formula(text, context=_CONTEXT)


def _rule(text: str, scope: _Scope | None = None) -> Translation:
    return Translator(scope or _Scope(), _TABLES).condition(text, context=_RULE)


def _refused(context: str, text: str, cited: str, problem: str) -> str:
    message = f"{context}: electrical expression {text!r}: {cited}: {problem}"
    return f"^{re.escape(message)}$"


_DECISION_TERMS = [
    "ger_usih(261)",
    "ger_usit(7)",
    "ger_pee(11)",
    "ener_interc(1, 3)",
    "ger_conjh(261, 1)",
    "ener_comerc(4)",
]


@pytest.mark.parametrize("term", _DECISION_TERMS)
def test_a_decision_term_in_a_se_condition_is_malformed(term: str) -> None:
    text = f"ger_usih(285) + se({term} > 0, 1, 2)"

    with pytest.raises(
        MalformedElectricalExpression, match=_refused(_CONTEXT, text, term, _DECISION)
    ):
        _formula(text)


@pytest.mark.parametrize("term", _DECISION_TERMS)
def test_a_decision_term_in_an_activation_rule_is_malformed(term: str) -> None:
    text = f"val_demanda(1) > 0 & 2 * {term} <= 5"

    with pytest.raises(
        MalformedElectricalExpression, match=_refused(_RULE, text, term, _DECISION)
    ):
        _rule(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "ger_usih(285) + se(se(demanda(1) > 0, ger_usih(261), 0) > 1, 1, 2)",
            id="a-branch-of-a-se-in-a-condition",
        ),
        pytest.param(
            "ger_usih(285) + se(se(ger_usih(261) > 0, 1, 0) > 0, 1, 2)",
            id="the-condition-of-a-se-in-a-condition",
        ),
        pytest.param(
            "se(demanda(1) > 0, se(ger_usih(261) > 0, 1, 0), 2) + ger_usih(285)",
            id="the-condition-of-a-se-in-a-branch",
        ),
    ],
)
def test_a_condition_holds_everything_written_inside_it(text: str) -> None:
    with pytest.raises(
        MalformedElectricalExpression,
        match=_refused(_CONTEXT, text, "ger_usih(261)", _DECISION),
    ):
        _formula(text)


def test_a_relation_is_checked_side_by_side() -> None:
    translator = Translator(_Scope(), _TABLES)
    rhs = "se(ger_usit(7) > 0, 1, 2)"

    with pytest.raises(
        MalformedElectricalExpression,
        match=_refused(_CONTEXT, rhs, "ger_usit(7)", _DECISION),
    ):
        translator.relation("ger_usih(261)", "<=", rhs, context=_CONTEXT)


@pytest.mark.parametrize(
    ("text", "scope", "cited"),
    [
        pytest.param(
            "ger_usih(285) + se(E > 0, 1, 2)",
            _named(E="ger_usih(261) + 1"),
            "E, which reads ger_usih(261)",
            id="an-expression",
        ),
        pytest.param(
            "ger_usih(285) + se(2 * E > 0, 1, 2)",
            _named(E="F - 1", F="ger_usit(7)"),
            "E, which reads ger_usit(7)",
            id="an-expression-through-another",
        ),
        pytest.param(
            "ger_usih(285) + se(re(7) > 0, 1, 2)",
            _Scope(
                bodies={
                    "restriction_7_formula": NamedText(
                        "ger_usih(261)", "restriction 7 formula"
                    )
                }
            ),
            "re(7), which reads ger_usih(261)",
            id="a-restriction-formula",
        ),
        pytest.param(
            "E + ger_usih(285)",
            _named(E="se(ger_usih(261) > 0, 1, 2)"),
            "ger_usih(261), in expression E",
            id="the-condition-of-a-cited-expression",
        ),
    ],
)
def test_a_named_expression_counts_with_its_body(
    text: str, scope: _Scope, cited: str
) -> None:
    with pytest.raises(
        MalformedElectricalExpression, match=_refused(_CONTEXT, text, cited, _DECISION)
    ):
        _formula(text, scope)


def test_an_expression_an_activation_rule_reads_counts_with_its_body() -> None:
    with pytest.raises(
        MalformedElectricalExpression,
        match=_refused(_RULE, "E > 0", "E, which reads ger_usih(261)", _DECISION),
    ):
        _rule("E > 0", _named(E="2 * ger_usih(261)"))


@pytest.mark.parametrize(
    ("text", "converted"),
    [
        pytest.param(
            "se(demanda(1) > 0 & val_demanda_sin <= A | carga_ande > 3, 1, 2)",
            "if(bus_load_value(0) > 0 and (bus_load_value(0) + bus_load_value(2) + "
            "bus_load_value(6)) <= @A or @carga_ande > 3, 1, 2)",
            id="loads-aliases-and-data-terms",
        ),
        pytest.param(
            "se(K > 0, 1, 2)",
            "if(@K > 0, 1, 2)",
            id="an-expression-of-data",
        ),
        pytest.param(
            "se(re(8) > 0, 1, 2)",
            "if(@restriction_8_formula > 0, 1, 2)",
            id="a-restriction-formula-of-data",
        ),
        pytest.param(
            "se(ger_usih(46) > 0, 1, 2)",
            "if(0 > 0, 1, 2)",
            id="a-term-written-as-zero",
        ),
        pytest.param(
            "se(ener_interc(1, 4) > 0, 1, 2)",
            "if(0 > 0, 1, 2)",
            id="an-interchange-no-line-joins",
        ),
        pytest.param(
            "se(se(demanda(1) > 0, 1, 2) > 1, 3, 4)",
            "if(if(bus_load_value(0) > 0, 1, 2) > 1, 3, 4)",
            id="a-se-in-a-condition",
        ),
        pytest.param(
            "se(demanda(1) <= 1, disp_usih(261) + 1, disp_usih(261))",
            "if(bus_load_value(0) <= 1, hydro_availability(14) + 1, "
            "hydro_availability(14))",
            id="an-availability-in-the-branches",
        ),
    ],
)
def test_a_condition_reads_input_data(text: str, converted: str) -> None:
    scope = replace(
        _named(K="val_demanda(3) - A"),
        bodies={
            "K": NamedText("val_demanda(3) - A", "expression K"),
            "restriction_8_formula": NamedText(
                "demanda(1) + 100", "restriction 8 formula"
            ),
        },
    )

    assert _formula(f"ger_usih(261) + {text}", scope).text == (
        f"hydro_generation(14) + {converted}"
    )


def test_an_activation_rule_reads_an_expression_of_data() -> None:
    scope = _named(K="val_demanda(3) - A")

    assert _rule("K > 0 | val_demanda(1) <= 5", scope).text == (
        "@K > 0 or bus_load_value(0) <= 5"
    )


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "se(ger_usih(261) > 0, 1, 2) + ger_usih(999)", id="an-absent-code"
        ),
        pytest.param(
            "se(ger_usih(261) > 0, 1, 2) + ger_usit(7)", id="a-term-not-converted"
        ),
        pytest.param(
            "se(ger_usit(7) > 0, 1, 2) + ger_usih(261)",
            id="a-term-not-converted-in-the-condition",
        ),
    ],
)
def test_conditions_are_not_checked_when_a_term_leaves_the_constraint_out(
    text: str,
) -> None:
    tables = replace(_TABLES, not_converted={"ger_usit": "no thermal here"})

    translated = Translator(_Scope(), tables).formula(text, context=_CONTEXT)

    assert translated.drops_constraint or translated.not_converted


@pytest.mark.parametrize(
    ("text", "cited"),
    [
        pytest.param(
            "ger_usih(285) + se(disp_usih(261) > 0, 1, 2)",
            "disp_usih(261)",
            id="a-se-condition",
        ),
        pytest.param(
            "ger_usih(285) + se(se(demanda(1) > 0, disp_usih(261), 0) > 1, 1, 2)",
            "disp_usih(261)",
            id="a-branch-of-a-se-in-a-condition",
        ),
        pytest.param(
            "ger_usih(285) + se(CAP > 0, 1, 2)",
            "CAP, which reads disp_usih(261)",
            id="an-expression",
        ),
    ],
)
def test_an_availability_in_a_condition_is_not_converted(text: str, cited: str) -> None:
    scope = _named(CAP="2 * disp_usih(261)")

    with pytest.raises(
        UnsupportedSourceError, match=_refused(_CONTEXT, text, cited, _AVAILABILITY)
    ):
        _formula(text, scope)


@pytest.mark.parametrize(
    "text",
    ["disp_usih(261) > 10", "val_demanda(1) > 1 & 2 * disp_usih(261) > 10"],
)
def test_an_availability_in_an_activation_rule_is_not_converted(text: str) -> None:
    with pytest.raises(
        UnsupportedSourceError,
        match=_refused(_RULE, text, "disp_usih(261)", _AVAILABILITY),
    ):
        _rule(text)


def test_a_condition_is_refused_at_its_first_term_novomodelo_refuses() -> None:
    first_availability = "se(disp_usih(261) + ger_usih(261) > 0, 1, 2)"
    first_decision = "se(ger_usih(261) + disp_usih(261) > 0, 1, 2)"

    with pytest.raises(UnsupportedSourceError, match=re.escape(_AVAILABILITY)):
        _formula(first_availability)
    with pytest.raises(MalformedElectricalExpression, match=re.escape(_DECISION)):
        _formula(first_decision)


@pytest.mark.parametrize(
    ("text", "scope", "cited"),
    [
        pytest.param(
            "se(demanda(1) > 0, 1, 2) > 1",
            _Scope(),
            "se(demanda(1) > 0, 1, 2)",
            id="in-the-rule",
        ),
        pytest.param(
            "val_demanda(1) > 0 | S > 0",
            _named(S="se(demanda(1) > 1, 1, 2)"),
            "S, which reads se(demanda(1) > 1, 1, 2)",
            id="in-an-expression-it-reads",
        ),
    ],
)
def test_a_se_in_an_activation_rule_is_not_converted(
    text: str, scope: _Scope, cited: str
) -> None:
    with pytest.raises(
        UnsupportedSourceError, match=_refused(_RULE, text, cited, _SE_IN_RULE)
    ):
        _rule(text, scope)


def test_a_se_in_an_activation_rule_is_refused_after_what_it_reads() -> None:
    text = "se(demanda(1) > 0, ger_usih(261), 0) > 1"

    with pytest.raises(
        MalformedElectricalExpression,
        match=_refused(_RULE, text, "ger_usih(261)", _DECISION),
    ):
        _rule(text)
