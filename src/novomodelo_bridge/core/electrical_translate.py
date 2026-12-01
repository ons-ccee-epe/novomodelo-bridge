"""Translate the source model's electrical texts into novomodelo's neutral
vocabulary and entity ids.

A source term cites an entity by its source-model code; the translated call
cites the novomodelo id the conversion gave that entity (:class:`EntityTables`).
:func:`translate_call` is the one place that maps a source term to its neutral
term. A term's arguments are entity codes only: no source term takes a block,
and a call given more arguments than its term takes is malformed.

novomodelo reads the load only as data, ``bus_load_value``. The system load is
written in place as the sum of the load of every bus of the case. The load as
an LP term, ``demanda`` and ``demanda_sin``, reads its value inside a
condition, which novomodelo reads as data alone, and is refused anywhere else.

Every other name a text cites, and the formula of the restriction an
``re(R)`` cites, translates to the node the track's
:class:`TranslationScope` gives. The translated text inlines, folds and
evaluates nothing: a ``se`` conditional is an ``if`` with its condition and
both branches translated. A formula and each side of a relation are then
lowered as novomodelo lowers them, with the named expressions they cite
inlined, to refuse a ``se`` novomodelo cannot select between
(:func:`~novomodelo_bridge.core.electrical_branches.check_branches`).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from novomodelo_bridge.core.electrical_branches import Body, check_branches
from novomodelo_bridge.core.electrical_language import (
    Binary,
    Call,
    Group,
    Keyword,
    MalformedElectricalExpression,
    Name,
    NameKind,
    NameScope,
    Node,
    Number,
    Param,
    Unary,
    classify_name,
    is_data_term,
    parse_condition,
    parse_expression,
    render,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

if TYPE_CHECKING:
    from collections.abc import Callable

#: Entity table -> {source-model code: novomodelo id}.
CodeMap = Mapping[str, Mapping[int, int]]

#: Source-model plant code -> {machine-set number: novomodelo unit-group id}.
MachineSets = Mapping[int, Mapping[int, int]]


@dataclass(frozen=True)
class EntityTables:
    """The ids a translated call cites.

    ``code_map`` and ``machine_sets`` are keyed by source-model codes, as the
    track derives them; ``contract_kinds`` maps a contract id to its declared
    kind, ``"import"`` or ``"export"``.
    """

    code_map: CodeMap
    machine_sets: MachineSets
    contract_kinds: Mapping[int, str]


class TermShape(Enum):
    """The argument list of a source term, spelled as a conversion error cites it;
    :func:`translate_call` builds the neutral call by the shape."""

    ENTITY = "code"
    NO_ENTITY = ""
    CONTRACT = "contract"
    LINE_FLOW = "from, to"
    UNIT_GROUP = "plant, machine_set"


@dataclass(frozen=True)
class TermRule:
    """The neutral term of a source term, and the ``code_map`` table its entity
    codes are looked up in (``None`` when it cites no entity)."""

    neutral: str
    shape: TermShape
    table: str | None = None


TERMS: Mapping[str, TermRule] = {
    "ger_usih": TermRule("hydro_generation", TermShape.ENTITY, "hydros"),
    "ger_usit": TermRule("thermal_generation", TermShape.ENTITY, "thermals"),
    "ger_pee": TermRule("non_controllable_generation", TermShape.ENTITY, "ncs_pee"),
    "disp_usih": TermRule("hydro_availability", TermShape.ENTITY, "hydros"),
    "val_demanda": TermRule("bus_load_value", TermShape.ENTITY, "submarkets"),
    "ener_comerc": TermRule("contract_{kind}", TermShape.CONTRACT, "contracts"),
    "ener_interc": TermRule("line_flow", TermShape.LINE_FLOW, "submarkets"),
    "ger_conjh": TermRule("hydro_generation", TermShape.UNIT_GROUP, "hydros"),
}

_NOT_IN_CASE: Mapping[str, str] = {
    "hydros": "hydro code {code} is not in the converted case",
    "thermals": "thermal code {code} is not in the converted case",
    "ncs_pee": "renewable park code {code} is not in the converted case",
    "submarkets": "submarket code {code} is not in the converted case",
    "contracts": (
        "contract number {code} is not in the converted case; a number declared "
        "by more than one contract cannot be translated"
    ),
}

#: Each load term that is an LP term in the source model, with the term that
#: reads the same load as data.
LOAD_AS_DATA: Mapping[str, str] = {
    "demanda": "val_demanda",
    "demanda_sin": "val_demanda_sin",
}

SYSTEM_LOAD = "val_demanda_sin"

_CODE_RE = re.compile(r"[0-9]+")


def translate_call(
    call: Call, tables: EntityTables, *, context: str, in_condition: bool
) -> Node:
    """Translate a source term call into its neutral term: a call, or the sum
    of the bus loads for the system load.

    ``context`` names where the call is written (``"restriction 405 formula"``);
    every error message starts with it and then cites the call as rendered
    from the source. ``in_condition`` is whether the call is written inside a
    condition: the text of an activation rule, or the first argument of a
    ``se`` and everything inside it.

    Raises
    ------
    MalformedElectricalExpression
        ``call`` names no source term (conditionals, references and data
        terms are not term calls and never reach here), its argument list
        does not fit the term's shape, or an entity argument is not a
        non-negative integer literal.
    UnsupportedSourceError
        ``call`` is a load as an LP term outside a condition, or the converted
        case has no entity for a code, or no unit group for a machine set.
    """
    name = _term_name(call, context, in_condition=in_condition)
    if name == SYSTEM_LOAD:
        if call.args:
            raise _TermCall(call, TermShape.NO_ENTITY, tables, context).malformed(
                "wrong number of arguments"
            )
        return bus_load_sum(tables)
    rule = TERMS.get(name)
    if rule is None:
        raise MalformedElectricalExpression(
            f"{context}: {render(call)}: unknown function {call.name!r}"
        )
    term = _TermCall(call, rule.shape, tables, context)
    match rule.shape, rule.table, call.args:
        case TermShape.ENTITY, str(table), (entity,):
            return Call(rule.neutral, (_number(term.entity_id(table, entity)),))
        case TermShape.CONTRACT, str(table), (contract,):
            contract_id = term.entity_id(table, contract)
            return Call(
                rule.neutral.format(kind=tables.contract_kinds[contract_id]),
                (_number(contract_id),),
            )
        case TermShape.LINE_FLOW, str(table), (source, target):
            return Call(
                rule.neutral,
                (
                    Keyword("source_bus", _number(term.entity_id(table, source))),
                    Keyword("target_bus", _number(term.entity_id(table, target))),
                ),
            )
        case TermShape.UNIT_GROUP, str(table), (plant, number):
            return Call(
                rule.neutral,
                (
                    _number(term.entity_id(table, plant)),
                    Keyword("unit_group", _number(term.unit_group(plant, number))),
                ),
            )
    raise term.malformed("wrong number of arguments")


def _term_name(written: Name | Call, context: str, *, in_condition: bool) -> str:
    """The source term *written* translates as: inside a condition, a load as
    an LP term reads its value; outside one, it is refused."""
    if written.name not in LOAD_AS_DATA:
        return written.name
    if in_condition:
        return LOAD_AS_DATA[written.name]
    # novomodelo reads the load only as data, by design: the load as an LP term
    # has no neutral term and is refused for good, not tracked as a gap.
    raise UnsupportedSourceError(
        f"{context}: {render(written)}: the load as an LP term is not supported; "
        "write val_demanda or val_demanda_sin to read the load as data"
    )


def bus_load_sum(tables: EntityTables) -> Node:
    """The load of every bus of the case, each bus once however many
    submarket codes name it, summed in ascending id order."""
    loads: list[Node] = [
        Call("bus_load_value", (_number(bus),))
        for bus in sorted(set(tables.code_map["submarkets"].values()))
    ]
    if not loads:
        raise ValueError("the case maps no bus, so its load cannot be summed")
    total = functools.reduce(lambda left, right: Binary("+", left, right), loads)
    return total if len(loads) == 1 else Group(total)


def _number(entity_id: int) -> Number:
    return Number(str(entity_id))


@dataclass(frozen=True)
class _TermCall:
    call: Call
    shape: TermShape
    tables: EntityTables
    context: str

    def unsupported(self, message: str) -> UnsupportedSourceError:
        return UnsupportedSourceError(f"{self.context}: {render(self.call)}: {message}")

    def malformed(self, problem: str) -> MalformedElectricalExpression:
        return MalformedElectricalExpression(
            f"{self.context}: {render(self.call)}: {problem}; expected "
            f"{self.call.name}({self.shape.value})"
        )

    def code(self, node: Node) -> int:
        if isinstance(node, Number) and _CODE_RE.fullmatch(node.text):
            return int(node.text)
        raise self.malformed(f"{render(node)} is not a non-negative integer code")

    def entity_id(self, table: str, node: Node) -> int:
        code = self.code(node)
        ids = self.tables.code_map[table]
        if code not in ids:
            raise self.unsupported(_NOT_IN_CASE[table].format(code=code))
        return ids[code]

    def unit_group(self, plant: Node, number: Node) -> int:
        plant_code, set_number = self.code(plant), self.code(number)
        sets = self.tables.machine_sets.get(plant_code, {})
        if set_number not in sets:
            raise self.unsupported(
                f"hydro plant {plant_code} has no machine set {set_number} in the "
                "converted case"
            )
        return sets[set_number]


@dataclass(frozen=True)
class NamedText:
    """The text that declares a named expression, and the context that names
    where it is written (``"expression FNXG"``)."""

    text: str
    context: str


class TranslationScope(NameScope, Protocol):
    """What one track's electrical file declares, as the translation reads it:
    the node each declared name, data term and ``re(R)`` translates to."""

    def expression(self, name: str) -> Node:
        """The node the declared expression *name* translates to."""
        ...

    def alias(self, name: str) -> Node:
        """The node the declared alias *name* translates to."""
        ...

    def data(self, name: str) -> Node:
        """The node the data term *name* translates to."""
        ...

    def reference(self, code: int, where: str) -> Node:
        """The node ``re(code)`` translates to.

        ``where`` names the text and cites the call; an error message starts
        with it.

        Raises
        ------
        MalformedElectricalExpression
            The file has no formula of restriction *code* for ``re`` to read.
        """
        ...

    def body(self, name: str) -> NamedText | None:
        """The text that declares the named expression ``@name``: a declared
        expression, or the formula of the restriction an ``re(R)`` reads.
        ``None`` for any other name the scope gives (an alias, a data term,
        an expression of data alone), which novomodelo reads as one value."""
        ...


_OPERATORS = ("<=", ">=", "==")


@dataclass(frozen=True)
class Translator:
    """Translate the texts of one track's electrical file into neutral texts.

    ``scope`` resolves the names and the references the texts cite.
    ``context`` names where a text is written (``"restriction 405 formula"``);
    every error message starts with it, and the translation errors then cite
    the text.

    Raises
    ------
    MalformedElectricalExpression
        A text does not parse; it cites a name or a function no rule
        translates; an ``re(R)`` cites anything but one integer code, or a
        restriction without a formula (:meth:`TranslationScope.reference`); a
        data term is called with arguments; a term call is malformed
        (:func:`translate_call`); the named expressions a text inlines cite
        each other in a cycle.
    UnsupportedSourceError
        A load as an LP term is written outside a condition; a term call
        cites an entity the converted case lacks (:func:`translate_call`); a
        formula or a side of a relation holds a ``se`` novomodelo cannot
        select between
        (:func:`~novomodelo_bridge.core.electrical_branches.check_branches`).
    """

    scope: TranslationScope
    tables: EntityTables
    _bodies: dict[str, Body | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def formula(self, text: str, *, context: str) -> str:
        """Translate an expression without a relation."""
        return render(self._expression(text, context))

    def relation(self, lhs: str, operator: str, rhs: str, *, context: str) -> str:
        """Translate ``lhs operator rhs``.

        Raises
        ------
        MalformedElectricalExpression
            ``operator`` is not ``<=``, ``>=`` or ``==``.
        """
        if operator not in _OPERATORS:
            raise MalformedElectricalExpression(
                f"{context}: operator {operator!r} is not one of "
                f"{', '.join(_OPERATORS)}"
            )
        return render(
            Binary(
                operator,
                self._expression(lhs, context),
                self._expression(rhs, context),
            )
        )

    def condition(self, text: str, *, context: str) -> str:
        """Translate the condition of an activation rule."""
        return render(
            self._translate(
                parse_in_context(parse_condition, text, context),
                _where(text, context),
                in_condition=True,
            )
        )

    def _expression(self, text: str, context: str) -> Node:
        translated, source = self._translation(text, context)
        check_branches(translated, source, _where(text, context), self._body)
        return translated

    def _translation(self, text: str, context: str) -> tuple[Node, Node]:
        source = parse_in_context(parse_expression, text, context)
        translated = self._translate(source, _where(text, context), in_condition=False)
        return translated, source

    def _body(self, name: str) -> Body | None:
        if name not in self._bodies:
            named = self.scope.body(name)
            self._bodies[name] = (
                None
                if named is None
                else Body(*self._translation(named.text, named.context), named.context)
            )
        return self._bodies[name]

    def _translate(self, node: Node, where: str, *, in_condition: bool) -> Node:
        def translate(child: Node) -> Node:
            return self._translate(child, where, in_condition=in_condition)

        match node:
            case Name(name):
                return self._name(name, where, in_condition=in_condition)
            case Call("se", (condition, *branches)):
                return Call(
                    "if",
                    (
                        self._translate(condition, where, in_condition=True),
                        *map(translate, branches),
                    ),
                )
            case Call("re"):
                return self._reference(node, where)
            case Call(name, args) if is_data_term(name):
                if args:
                    raise MalformedElectricalExpression(
                        f"{where}: {render(node)}: data term {name} takes no arguments"
                    )
                return self._name(name, where, in_condition=in_condition)
            case Call():
                return translate_call(
                    node, self.tables, context=where, in_condition=in_condition
                )
            case Unary(op, operand):
                return Unary(op, translate(operand))
            case Binary(op, left, right):
                return Binary(op, translate(left), translate(right))
            case Group(inner):
                return Group(translate(inner))
            case Number() | Param() | Keyword():
                return node

    def _name(self, name: str, where: str, *, in_condition: bool) -> Node:
        match classify_name(name, self.scope):
            case NameKind.EXPRESSION:
                return self.scope.expression(name)
            case NameKind.ALIAS:
                return self.scope.alias(name)
            case NameKind.LOAD:
                term = _term_name(Name(name), where, in_condition=in_condition)
                return translate_call(
                    Call(term, ()),
                    self.tables,
                    context=where,
                    in_condition=in_condition,
                )
            case NameKind.DATA | NameKind.SMALL_PLANT:
                return self.scope.data(name)
            case NameKind.UNRECOGNIZED:
                raise MalformedElectricalExpression(
                    f"{where}: unknown name {name!r}; it is not a declared "
                    "expression or alias, a load term or a data term"
                )

    def _reference(self, reference: Call, where: str) -> Node:
        cited = f"{where}: {render(reference)}"
        code = reference_code(reference)
        if code is None:
            raise MalformedElectricalExpression(
                f"{cited}: expected re(code), one non-negative integer restriction code"
            )
        return self.scope.reference(code, cited)


def reference_code(reference: Call) -> int | None:
    """The restriction code an ``re(R)`` call cites, ``None`` unless its one
    argument is a non-negative integer literal."""
    match reference.args:
        case (Number(text),) if _CODE_RE.fullmatch(text):
            return int(text)
    return None


def parse_in_context(parse: Callable[[str], Node], text: str, context: str) -> Node:
    """``parse(text)``, a syntax error's message prefixed by *context*.

    Raises
    ------
    MalformedElectricalExpression
        *text* does not parse.
    """
    try:
        return parse(text)
    except MalformedElectricalExpression as error:
        raise MalformedElectricalExpression(f"{context}: {error}") from error


def _where(text: str, context: str) -> str:
    return f"{context}: electrical expression {text!r}"
