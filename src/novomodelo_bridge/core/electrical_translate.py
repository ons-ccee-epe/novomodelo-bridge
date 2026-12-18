"""Translate the source model's electrical texts into novomodelo's neutral
vocabulary and entity ids.

A source term cites an entity by its source-model code; the translated call
cites the novomodelo id the conversion gave that entity (:class:`EntityTables`).
:func:`translate_call` is the one place that maps a source term to its neutral
term. A term's arguments are entity codes only: no source term takes a block,
and a call given more arguments than its term takes is malformed.

novomodelo reads the load only as data. The submarket's demand is the own
load of its bus, ``load_value``, and the system load is written in place as the
sum of the own loads of every bus of the case. The load as an LP term,
``demanda`` and ``demanda_sin``, is written as that data too.
Inside a condition, which novomodelo reads as data alone, the source model
reads the same value; anywhere else it also adds the constraint's multiplier
to the marginal cost of the buses whose load the term reads, which the case
cannot, and the translation lists the term (:attr:`Translation.load_terms`,
:func:`load_term_diagnostic`).

A term on an entity outside the case is written as ``0`` and reported by its
cause (:class:`~novomodelo_bridge.core.outside_terms.OutsideTerm`): an
entity the case leaves out because it generates nothing, a pair of buses no
line joins, a code the case does not hold, or a machine set whose bus another
set of its plant shares. Whether that leaves the term or the whole constraint
out is the track's to apply (:class:`Translation`). A term the track's case
cannot carry (:attr:`EntityTables.not_converted`) is written as ``0`` too and
listed, for the track to leave its constraint out.

A condition's connectives ``&`` and ``|`` are written ``and`` and ``or``, the
only ones novomodelo reads.

A hydraulic flow formula has its own entry point,
:func:`translate_flow_formula`, and its own terms (:data:`FLOW_TERMS`): a linear
combination of flows, with no condition, name, reference or data term.

Every other name a text cites, and the formula of the restriction an
``re(R)`` cites, translates to the node the track's
:class:`TranslationScope` gives. The translated text inlines, folds and
evaluates nothing: a ``se`` conditional is an ``if`` with its condition and
both branches translated. A formula, each side of a relation and an
activation rule are then checked, with the named expressions they cite
inlined, by
:func:`~novomodelo_bridge.core.electrical_conditions.check_conditions` and
:func:`~novomodelo_bridge.core.electrical_lowering.check_lowering`.
:func:`reject_cycles` refuses named expressions that cite each other in a
cycle.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from novomodelo_bridge.core.diagnostics import Diagnostic, DiagnosticTable, Severity
from novomodelo_bridge.core.electrical_conditions import check_conditions
from novomodelo_bridge.core.electrical_language import (
    PEQ_PREFIX,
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
    iter_nodes,
    parse_condition,
    parse_expression,
    render,
)
from novomodelo_bridge.core.electrical_lowering import DATA_TERMS, Body, check_lowering
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.core.outside_terms import OutsideTerm

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence

#: Entity table -> {source-model code: novomodelo id}.
CodeMap = Mapping[str, Mapping[int, int]]

#: Source-model plant code -> {machine-set number: id of the bus its novomodelo
#: unit group sits on}.
MachineSets = Mapping[int, Mapping[int, int]]


@dataclass(frozen=True)
class EntityTables:
    """The ids a translated call cites, and the entities outside the case.

    ``code_map`` and ``machine_sets`` are keyed by source-model codes, as the
    track derives them; ``contract_kinds`` maps a contract id to its declared
    kind, ``"import"`` or ``"export"``. ``lines`` holds the bus-id pair of each
    line of the case, the lower id first, and ``parallel_lines`` the pairs of
    ``lines`` that more than one line of the case joins. ``idle`` holds, by
    ``code_map`` table, the codes of the entities the case leaves out because
    they generate nothing. ``not_converted`` maps each source term the track's
    case cannot carry, by its function or data term name and every ``peq_``
    series by :data:`PEQ_PREFIX`, to the reason.
    """

    code_map: CodeMap
    machine_sets: MachineSets
    contract_kinds: Mapping[int, str]
    lines: frozenset[tuple[int, int]]
    idle: Mapping[str, frozenset[int]]
    not_converted: Mapping[str, str] = field(default_factory=dict)
    parallel_lines: frozenset[tuple[int, int]] = frozenset()


class TermShape(Enum):
    """The argument list of a source term, spelled as a conversion error cites it;
    :func:`translate_call` builds the neutral call by the shape."""

    ENTITY = "code"
    NO_ENTITY = ""
    CONTRACT = "contract"
    LINE_FLOW = "from, to"
    MACHINE_SET = "plant, machine_set"

    @property
    def arity(self) -> int:
        """How many arguments the term takes."""
        return len(self.value.split(", ")) if self.value else 0


@dataclass(frozen=True)
class TermRule:
    """The neutral term of a source term, and the ``code_map`` table its entity
    codes are looked up in."""

    neutral: str
    shape: TermShape
    table: str


TERMS: Mapping[str, TermRule] = {
    "ger_usih": TermRule("hydro_generation", TermShape.ENTITY, "hydros"),
    "ger_usit": TermRule("thermal_generation", TermShape.ENTITY, "thermals"),
    "ger_pee": TermRule("non_controllable_generation", TermShape.ENTITY, "ncs_pee"),
    "disp_usih": TermRule("hydro_availability", TermShape.ENTITY, "hydros"),
    "val_demanda": TermRule("load_value", TermShape.ENTITY, "submarkets"),
    "ener_comerc": TermRule("contract_{kind}", TermShape.CONTRACT, "contracts"),
    "ener_interc": TermRule("line_flow", TermShape.LINE_FLOW, "submarkets"),
    "ger_conjh": TermRule("hydro_generation", TermShape.MACHINE_SET, "hydros"),
}

#: The terms of a hydraulic flow formula. They stay out of :data:`TERMS`: an
#: electrical formula would otherwise accept them.
FLOW_TERMS: Mapping[str, TermRule] = {
    "qtur": TermRule("hydro_turbined", TermShape.ENTITY, "hydros"),
    "qver": TermRule("hydro_spillage", TermShape.ENTITY, "hydros"),
    "qdef": TermRule("hydro_outflow", TermShape.ENTITY, "hydros"),
    "qdes": TermRule("hydro_diversion", TermShape.ENTITY, "hydros"),
    "qbom": TermRule("pumping_flow", TermShape.ENTITY, "pumping_stations"),
}

#: The entity each ``code_map`` table holds, as an outside term names what the
#: case lacks.
ENTITY_KINDS: Mapping[str, str] = {
    "hydros": "hydro plant",
    "thermals": "thermal plant",
    "ncs_pee": "renewable park",
    "submarkets": "submarket",
    "contracts": "contract",
    "pumping_stations": "pumping station",
}

#: Each load term that is an LP term in the source model, with the term that
#: reads the same load as data.
LOAD_AS_DATA: Mapping[str, str] = {
    "demanda": "val_demanda",
    "demanda_sin": "val_demanda_sin",
}

SYSTEM_LOAD = "val_demanda_sin"

_CODE_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class OutsideHit:
    """A term on an entity outside the case, which the translation writes as
    ``0``: the term as the source writes it, why the entity is outside, and
    what the case lacks (``"hydro plant"``, ``"machine set"``, ``"line"``,
    ``"bus of its own"``)."""

    term: str
    cause: OutsideTerm
    missing: str


@dataclass(frozen=True)
class NotConverted:
    """A term the track's case cannot carry (:attr:`EntityTables.not_converted`),
    which the translation writes as ``0``: the term as the source writes it
    and the reason."""

    term: str
    reason: str


@dataclass(frozen=True)
class Translation:
    """A text in novomodelo's vocabulary and ids.

    ``outside`` holds the terms on entities outside the case the text reaches,
    in its own text and in the named expressions it cites, directly or
    through others, each once, in the order first reached. ``has_lp_term`` is
    whether the text, with those named expressions inlined and the outside
    terms written as ``0``, writes an LP term: a call other than a data term,
    an ``if`` writing only the LP terms of its branches. ``load_terms``
    holds each load as an LP term the text writes outside a condition, as the
    source writes it, in its own text and in the named expressions it cites
    outside a condition, directly or through others, each once, in the order
    first reached; a condition holds none. ``not_converted`` holds the terms
    the track's case cannot carry the text reaches, as ``outside`` does.
    """

    text: str
    outside: tuple[OutsideHit, ...]
    has_lp_term: bool
    load_terms: tuple[str, ...]
    not_converted: tuple[NotConverted, ...] = ()

    @property
    def drops_constraint(self) -> bool:
        """Whether an outside term leaves the whole constraint out."""
        return any(hit.cause.drops_constraint for hit in self.outside)


class _Outside(Exception):
    """A term call cites an entity outside the case (:class:`OutsideHit`)."""

    def __init__(self, hit: OutsideHit) -> None:
        super().__init__(hit)
        self.hit = hit


def translate_call(
    call: Call, tables: EntityTables, *, context: str
) -> Node | OutsideHit | NotConverted:
    """Translate a source term call into its neutral term: a call, or the sum
    of the bus loads for the system load; an :class:`OutsideHit` when the call
    cites an entity outside the case, and a :class:`NotConverted` when the
    track's case cannot carry the term, once its arguments fit the term.

    A code of an ``idle`` entity is outside the case as
    ``OutsideTerm.NOT_GENERATING``, checked first, and a code no table holds, or
    a machine set the plant lacks, as ``OutsideTerm.ABSENT``. A machine set
    whose bus another set of the plant shares is outside as
    ``OutsideTerm.SHARED_BUS``. An ``ener_interc`` pair of buses no line joins is
    outside as ``OutsideTerm.NO_LINE``. A load as an LP term translates as the
    term that reads the same load as data (:data:`LOAD_AS_DATA`).

    ``context`` names where the call is written (``"restriction 405 formula"``);
    every error message starts with it and then cites the call as rendered
    from the source.

    Raises
    ------
    MalformedElectricalExpression
        ``call`` names no source term (conditionals, references and data
        terms are not term calls and never reach here), its argument list
        does not fit the term's shape, or an entity argument is not a
        non-negative integer literal.
    UnsupportedSourceError
        ``call`` cites an ``ener_interc`` pair of buses more than one line joins
        (``parallel_lines``).
    """
    name = LOAD_AS_DATA.get(call.name, call.name)
    if name == SYSTEM_LOAD:
        if call.args:
            raise _TermCall(call, TermShape.NO_ENTITY, tables, context).malformed(
                "wrong number of arguments"
            )
        return own_load_sum(tables)
    rule = TERMS.get(name)
    if rule is None:
        raise MalformedElectricalExpression(
            f"{context}: {render(call)}: unknown function {call.name!r}"
        )
    term = _TermCall(call, rule.shape, tables, context)
    if (reason := tables.not_converted.get(call.name)) is not None:
        term.check_arguments()
        return NotConverted(render(call), reason)
    return _neutral_or_outside(term, rule)


def _neutral_or_outside(term: _TermCall, rule: TermRule) -> Node | OutsideHit:
    try:
        return _neutral_call(term, rule)
    except _Outside as outside:
        return outside.hit


def _neutral_call(term: _TermCall, rule: TermRule) -> Node:
    match rule.shape, rule.table, term.call.args:
        case TermShape.ENTITY, table, (entity,):
            return Call(rule.neutral, (_number(term.entity_id(table, entity)),))
        case TermShape.CONTRACT, table, (contract,):
            contract_id = term.entity_id(table, contract)
            return Call(
                rule.neutral.format(kind=term.tables.contract_kinds[contract_id]),
                (_number(contract_id),),
            )
        case TermShape.LINE_FLOW, table, (source, target):
            buses = term.entity_id(table, source), term.entity_id(table, target)
            pair = min(buses), max(buses)
            if pair not in term.tables.lines:
                raise term.outside(OutsideTerm.NO_LINE, "line")
            if pair in term.tables.parallel_lines:
                raise term.unsupported(
                    "more than one line of the case joins the two submarkets, so "
                    "the term is not converted yet"
                )
            return Call(
                rule.neutral,
                (
                    Keyword("source_bus", _number(buses[0])),
                    Keyword("target_bus", _number(buses[1])),
                ),
            )
        case TermShape.MACHINE_SET, table, (plant, number):
            return Call(
                rule.neutral,
                (
                    _number(term.entity_id(table, plant)),
                    Keyword("bus", _number(term.machine_set_bus(plant, number))),
                ),
            )
    raise term.malformed("wrong number of arguments")


def translate_flow_formula(
    text: str, tables: EntityTables, *, context: str
) -> Translation:
    """Translate a hydraulic flow formula: numbers, signs, ``+ - * /`` and
    parentheses around :data:`FLOW_TERMS` calls, each call translated as
    :func:`translate_call` translates a source term.

    A call on an entity outside *tables* is written as ``0`` and listed in
    :attr:`Translation.outside`. *context* names where the formula is written
    (``"restricao-vazao.csv: RHQ 4 formula"``); every error message starts
    with it.

    Raises
    ------
    MalformedElectricalExpression
        *text* does not parse; it holds any other construct, such as a call
        outside :data:`FLOW_TERMS`, a name, a ``se`` or an ``re``; a call is
        malformed (:func:`translate_call`); or the result is not linear
        (:func:`~novomodelo_bridge.core.electrical_lowering.check_lowering`).
    """
    source = parse_in_context(parse_expression, text, context)
    where = _where(text, context)
    outside: dict[OutsideHit, None] = {}

    def translate(node: Node) -> Node:
        match node:
            case Number():
                return node
            case Unary(op, operand):
                return Unary(op, translate(operand))
            case Binary(op, left, right):
                return Binary(op, translate(left), translate(right))
            case Group(inner):
                return Group(translate(inner))
            case Call(name) if name in FLOW_TERMS:
                rule = FLOW_TERMS[name]
                translated = _neutral_or_outside(
                    _TermCall(node, rule.shape, tables, where), rule
                )
                if isinstance(translated, OutsideHit):
                    outside[translated] = None
                    return Number("0")
                return translated
        raise MalformedElectricalExpression(
            f"{where}: {render(node)} is not a flow term; a flow formula holds "
            f"numbers, + - * / and the terms {', '.join(FLOW_TERMS)}"
        )

    translated = translate(source)
    check_lowering(translated, source, where, lambda _name: None)
    return Translation(
        render(translated),
        tuple(outside),
        any(isinstance(node, Call) for node in iter_nodes(translated)),
        (),
    )


def own_load_sum(tables: EntityTables) -> Node:
    """The own load of every bus of the case, each bus once however many
    submarket codes name it, summed in ascending id order. A bus's own load
    has the bus's id."""
    loads: list[Node] = [
        Call("load_value", (_number(bus),))
        for bus in sorted(set(tables.code_map["submarkets"].values()))
    ]
    if not loads:
        raise ValueError("the case maps no bus, so its load cannot be summed")
    total = functools.reduce(lambda left, right: Binary("+", left, right), loads)
    return total if len(loads) == 1 else Group(total)


def load_term_diagnostic(
    code: str, rows: Sequence[tuple[int, str]], *, source: str
) -> Diagnostic:
    """The warning for converted constraints that write a load as an LP term
    outside a condition, one ``(constraint, term)`` row each; *source* names
    the file that holds the texts."""
    unique = sorted(set(rows))
    return Diagnostic(
        code=code,
        severity=Severity.WARNING,
        category="Special constraints",
        title=f"Electric constraint demand terms left out of the CMO ({len(unique)})",
        summary=(
            "The listed constraints write their demand as demanda or demanda_sin, "
            "so the source model adds each constraint's multiplier to the "
            "marginal cost (CMO) of every submarket whose load the term reads. "
            "The case reads the demand as data and cannot do that, so wherever "
            "a listed constraint binds, the case's CMO differs from the source "
            "model's."
        ),
        table=DiagnosticTable(
            columns=["Constraint", "Term"],
            rows=[list(row) for row in unique],
            justify=["right", "left"],
        ),
        remediation=(
            "If the constraint's multiplier should not count in the CMO, write "
            f"the term as val_demanda or val_demanda_sin in {source}."
        ),
    )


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

    def check_arguments(self) -> None:
        if len(self.call.args) != self.shape.arity:
            raise self.malformed("wrong number of arguments")
        for argument in self.call.args:
            self.code(argument)

    def outside(self, cause: OutsideTerm, missing: str) -> _Outside:
        return _Outside(OutsideHit(render(self.call), cause, missing))

    def entity_id(self, table: str, node: Node) -> int:
        code = self.code(node)
        if code in self.tables.idle.get(table, frozenset()):
            raise self.outside(OutsideTerm.NOT_GENERATING, ENTITY_KINDS[table])
        ids = self.tables.code_map[table]
        if code not in ids:
            raise self.outside(OutsideTerm.ABSENT, ENTITY_KINDS[table])
        return ids[code]

    def machine_set_bus(self, plant: Node, number: Node) -> int:
        buses = self.tables.machine_sets.get(self.code(plant), {})
        set_number = self.code(number)
        if set_number not in buses:
            raise self.outside(OutsideTerm.ABSENT, "machine set")
        bus = buses[set_number]
        if list(buses.values()).count(bus) > 1:
            # TRACKED NOVOMODELO-GAP (C49): novomodelo reads a plant's
            # generation by bus, not by unit group.
            raise self.outside(OutsideTerm.SHARED_BUS, "bus of its own")
        return bus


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

_CONNECTIVES = {"&": "and", "|": "or"}


@dataclass
class _Found:
    """What translating one text finds in it (:class:`Translation`)."""

    outside: list[OutsideHit] = field(default_factory=list)
    loads: list[str] = field(default_factory=list)
    not_converted: list[NotConverted] = field(default_factory=list)


@dataclass(frozen=True)
class _Named:
    """A named expression as the translator inlines it, with what translating
    its own text found."""

    body: Body
    outside: tuple[OutsideHit, ...]
    loads: tuple[str, ...]
    not_converted: tuple[NotConverted, ...]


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
        each other in a cycle; a condition reads an LP term
        (:func:`~novomodelo_bridge.core.electrical_conditions.check_conditions`);
        a text is not linear, divides by zero or holds a value that is not
        finite (:func:`~novomodelo_bridge.core.electrical_lowering.check_lowering`).
    UnsupportedSourceError
        A term call cites an ``ener_interc`` pair of buses more than one line
        joins (:func:`translate_call`); a condition reads a plant's
        availability, or an activation rule holds a ``se``
        (:func:`~novomodelo_bridge.core.electrical_conditions.check_conditions`);
        a formula or a side of a relation holds a ``se`` novomodelo cannot
        select between, or a plant's availability that scales an LP term
        (:func:`~novomodelo_bridge.core.electrical_lowering.check_lowering`).

    These checks run only when no outside term leaves the constraint out and
    the text reaches no term the case cannot carry.
    """

    scope: TranslationScope
    tables: EntityTables
    _named: dict[str, _Named | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def formula(self, text: str, *, context: str) -> Translation:
        """Translate an expression without a relation."""
        node, outside, loads, not_converted = self._expression(text, context)
        return Translation(
            render(node),
            outside,
            self._has_lp_term(node, set()),
            loads,
            not_converted,
        )

    def relation(
        self, lhs: str, operator: str, rhs: str, *, context: str
    ) -> Translation:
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
        left, left_outside, left_loads, left_not = self._expression(lhs, context)
        right, right_outside, right_loads, right_not = self._expression(rhs, context)
        return Translation(
            render(Binary(operator, left, right)),
            tuple(dict.fromkeys((*left_outside, *right_outside))),
            self._has_lp_term(left, set()) or self._has_lp_term(right, set()),
            tuple(dict.fromkeys((*left_loads, *right_loads))),
            tuple(dict.fromkeys((*left_not, *right_not))),
        )

    def condition(self, text: str, *, context: str) -> Translation:
        """Translate the condition of an activation rule."""
        where = _where(text, context)
        source = parse_in_context(parse_condition, text, context)
        own = _Found()
        node = self._translate(source, where, own, in_condition=True)
        outside, not_converted = self._reached(node, own)
        if _kept(outside, not_converted):
            check_conditions(node, source, where, self._body, rule=True)
            check_lowering(node, source, where, self._body, rule=True)
        return Translation(
            render(node), outside, self._has_lp_term(node, set()), (), not_converted
        )

    def _expression(
        self, text: str, context: str
    ) -> tuple[Node, tuple[OutsideHit, ...], tuple[str, ...], tuple[NotConverted, ...]]:
        translated, source, own = self._translation(text, context)
        outside, not_converted = self._reached(translated, own)
        if _kept(outside, not_converted):
            where = _where(text, context)
            check_conditions(translated, source, where, self._body)
            check_lowering(translated, source, where, self._body)
        return translated, outside, self._loads(translated, own.loads), not_converted

    def _translation(self, text: str, context: str) -> tuple[Node, Node, _Found]:
        source = parse_in_context(parse_expression, text, context)
        own = _Found()
        translated = self._translate(
            source, _where(text, context), own, in_condition=False
        )
        return translated, source, own

    def _lookup(self, name: str) -> _Named | None:
        if name not in self._named:
            text = self.scope.body(name)
            if text is None:
                self._named[name] = None
            else:
                translated, source, own = self._translation(text.text, text.context)
                self._named[name] = _Named(
                    Body(translated, source, text.context),
                    tuple(own.outside),
                    tuple(own.loads),
                    tuple(own.not_converted),
                )
        return self._named[name]

    def _body(self, name: str) -> Body | None:
        named = self._lookup(name)
        return None if named is None else named.body

    def _reached(
        self, node: Node, own: _Found
    ) -> tuple[tuple[OutsideHit, ...], tuple[NotConverted, ...]]:
        outside = dict.fromkeys(own.outside)
        not_converted = dict.fromkeys(own.not_converted)
        for named in self._cited(node):
            outside.update(dict.fromkeys(named.outside))
            not_converted.update(dict.fromkeys(named.not_converted))
        return tuple(outside), tuple(not_converted)

    def _loads(self, node: Node, own: Iterable[str]) -> tuple[str, ...]:
        loads = dict.fromkeys(own)
        for named in self._cited(node, walk=_outside_conditions):
            loads.update(dict.fromkeys(named.loads))
        return tuple(loads)

    def _cited(
        self, node: Node, walk: Callable[[Node], Iterable[Node]] = iter_nodes
    ) -> Iterator[_Named]:
        """The named expressions *node* cites, directly or through others,
        each once, however they cite each other; *walk* gives the nodes of a
        text that count."""
        seen: set[str] = set()
        pending = [node]
        while pending:
            for current in walk(pending.pop()):
                if isinstance(current, Param) and current.name not in seen:
                    seen.add(current.name)
                    if (named := self._lookup(current.name)) is not None:
                        yield named
                        pending.append(named.body.translated)

    def _has_lp_term(self, node: Node, seen: set[str]) -> bool:
        match node:
            case Call("if", (_, *branches)):
                return any(self._has_lp_term(branch, seen) for branch in branches)
            case Call(name) if name in DATA_TERMS:
                return False
            case Call():
                return True
            case Param(name) if name not in seen:
                seen.add(name)
                named = self._lookup(name)
                return named is not None and self._has_lp_term(
                    named.body.translated, seen
                )
            case Unary(_, operand) | Group(operand):
                return self._has_lp_term(operand, seen)
            case Binary(_, left, right):
                return self._has_lp_term(left, seen) or self._has_lp_term(right, seen)
        return False

    def _translate(
        self, node: Node, where: str, found: _Found, *, in_condition: bool
    ) -> Node:
        def translate(child: Node) -> Node:
            return self._translate(child, where, found, in_condition=in_condition)

        match node:
            case Name(name):
                return self._name(name, where, found, in_condition=in_condition)
            case Call("se", (condition, *branches)):
                return Call(
                    "if",
                    (
                        self._translate(condition, where, found, in_condition=True),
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
                return self._name(name, where, found, in_condition=in_condition)
            case Call():
                return self._call(node, node, where, found, in_condition=in_condition)
            case Unary(op, operand):
                return Unary(op, translate(operand))
            case Binary(op, left, right):
                return Binary(
                    _CONNECTIVES.get(op, op), translate(left), translate(right)
                )
            case Group(inner):
                return Group(translate(inner))
            case Number() | Param() | Keyword():
                return node

    def _call(
        self,
        call: Call,
        written: Name | Call,
        where: str,
        found: _Found,
        *,
        in_condition: bool,
    ) -> Node:
        """*call* translated; *written* is how the source spells it."""
        translated = translate_call(call, self.tables, context=where)
        if isinstance(translated, OutsideHit):
            found.outside.append(translated)
            return Number("0")
        if isinstance(translated, NotConverted):
            found.not_converted.append(translated)
            return Number("0")
        if call.name in LOAD_AS_DATA and not in_condition:
            # TRACKED NOVOMODELO-GAP (C36): novomodelo reads the load only as
            # data, so the constraint's multiplier does not enter the bus
            # marginal cost as the source model adds it. Remove when novomodelo
            # accepts a load term whose multiplier enters the bus marginal cost.
            found.loads.append(render(written))
        return translated

    def _name(
        self, name: str, where: str, found: _Found, *, in_condition: bool
    ) -> Node:
        match classify_name(name, self.scope):
            case NameKind.EXPRESSION:
                return self.scope.expression(name)
            case NameKind.ALIAS:
                return self.scope.alias(name)
            case NameKind.LOAD:
                return self._call(
                    Call(name, ()), Name(name), where, found, in_condition=in_condition
                )
            case NameKind.DATA | NameKind.SMALL_PLANT as kind:
                key = PEQ_PREFIX if kind is NameKind.SMALL_PLANT else name
                if (reason := self.tables.not_converted.get(key)) is not None:
                    found.not_converted.append(NotConverted(name, reason))
                    return Number("0")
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


def restriction_formula_name(code: int) -> str:
    """The name of the expression an ``re(code)`` reads: the formula of
    restriction *code*."""
    return f"restriction_{code}_formula"


def reject_cycles[K: Hashable](
    cited: Mapping[K, Sequence[K]], roots: Iterable[K], label: Callable[[K], str]
) -> None:
    """Fail when the named expressions *roots* reach cite each other in a
    cycle, which novomodelo rejects.

    ``cited[key]`` lists the keys the text of *key* cites itself, in text
    order; a key it lacks cites none. *label* names a key in the message.

    Raises
    ------
    MalformedElectricalExpression
        The first cycle reached, from the roots in order, each key by its
        label and the repeated key at both ends (``A -> B -> A``).
    """
    path: list[K] = []
    acyclic: set[K] = set()

    def visit(key: K) -> None:
        if key in path:
            cycle = [*path[path.index(key) :], key]
            raise MalformedElectricalExpression(
                "electrical expressions form a cycle: "
                + " -> ".join(label(step) for step in cycle)
            )
        if key not in acyclic:
            path.append(key)
            for successor in cited.get(key, ()):
                visit(successor)
            path.pop()
            acyclic.add(key)

    for root in roots:
        visit(root)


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


def _kept(outside: Iterable[OutsideHit], not_converted: Sequence[NotConverted]) -> bool:
    """Whether a text with these terms keeps its constraint."""
    return not not_converted and not any(hit.cause.drops_constraint for hit in outside)


def _outside_conditions(node: Node) -> Iterator[Node]:
    """*node* and the nodes below it, in pre-order, but no ``if`` condition
    nor anything inside one."""
    yield node
    match node:
        case Call("if", (_, *branches)):
            children: Iterable[Node] = branches
        case Call(_, args):
            children = args
        case Unary(_, operand) | Group(operand) | Keyword(_, operand):
            children = (operand,)
        case Binary(_, left, right):
            children = (left, right)
        case _:
            children = ()
    for child in children:
        yield from _outside_conditions(child)
