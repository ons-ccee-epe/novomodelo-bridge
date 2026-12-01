"""Refuse a translated text novomodelo cannot lower to one linear form.

novomodelo lowers each side of a constraint to one linear form. It types the
text first, and refuses a product of two LP variables, or a division by an
expression that reads one, as not linear. It then folds each operation on two
numbers into one, in a condition too, and refuses a division by zero and a
value that is not finite. An ``if`` selects only the constant of the form:
its branches must write the same LP variables with the same coefficients, and
an ``if`` that multiplies or divides an LP variable would make a coefficient
depend on the condition. A plant's availability cannot be the coefficient of
an LP variable either. :func:`check_lowering` types the text and builds the
forms as novomodelo does, and refuses what novomodelo refuses for these
reasons.

A coefficient is compared as a program over numbers, parameters and data: an
operation on two numbers is folded into one, and nothing else is simplified
or reordered. So ``2 * 3 * x`` and ``6 * x`` give ``x`` the same
coefficient, ``@a * 2 * x`` and ``2 * @a * x`` do not, and ``0 * x`` still
writes ``x``. A named expression the text cites is inlined; a parameter is one
value.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

from novomodelo_bridge.core.electrical_language import (
    Binary,
    Call,
    Group,
    MalformedElectricalExpression,
    Node,
    Number,
    Param,
    Unary,
    render,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping


@dataclass(frozen=True)
class Body:
    """A named expression as :func:`check_lowering` inlines it: its translated
    tree, the source tree it was translated from, and the context that names
    where it is written (``"expression FNXG"``)."""

    translated: Node
    source: Node
    context: str


def check_lowering(
    translated: Node,
    source: Node,
    where: str,
    bodies: Callable[[str], Body | None],
    *,
    rule: bool = False,
) -> None:
    """Refuse *translated*, the translation of *source*, when it, or a named
    expression it inlines, is not linear, divides by zero or holds a value
    that is not finite, holds an ``if`` that selects anything but a
    constant, or a plant's availability that multiplies or divides an LP
    variable; with *rule*, *translated* is an activation rule, all of which is
    a condition.

    *where* names the text (``"restriction 405: electrical expression
    '...'"``), and every message starts with it. ``bodies(name)`` gives the
    named expression ``@name`` inlines, or ``None`` for a parameter. The
    text is typed before it is lowered, as novomodelo types it, so a product
    that is not linear is refused before the branches are compared. A message
    cites the step of the product or the sum up to the operand it refuses, the
    number, or the ``se``, as written, and the expression it is written in
    when that is not the text itself.

    Raises
    ------
    MalformedElectricalExpression
        A product of two LP variables, or a division by an expression that
        reads one; a division by zero; a number, or an operation on two
        numbers, whose value is not finite; or the named expressions the text
        inlines cite each other in a cycle.
    UnsupportedSourceError
        The branches of a ``se`` write different LP variables or give one
        different coefficients, or a ``se`` or a plant's availability
        multiplies or divides an LP variable.
    """
    _Typing(where, bodies).linear(translated, source, None)
    lowering = _Lowering(where, bodies)
    if rule:
        lowering.condition(translated, source, None)
    else:
        lowering.lower(translated, source, None)


class _Refused(Exception):
    """An operation on two numbers novomodelo does not fold; the message says
    why."""


@dataclass(frozen=True)
class _Leaf:
    """A number (``"lit"``), a parameter (``"param"``), or a data term
    (``"data"``) or a plant capacity (``"capacity"``) by its call."""

    kind: str
    value: float | str


@dataclass(frozen=True)
class _Selector:
    """The value of the *index*-th ``se`` the lowering selects a constant by:
    *se* as written, in the expression *context* (``None`` for the text
    itself)."""

    index: int
    se: Node
    context: str | None


@dataclass(frozen=True)
class _Operation:
    name: str
    operands: tuple[_Program, ...]


type _Program = _Leaf | _Selector | _Operation

_ONE = _Leaf("lit", 1.0)
_ZERO = _Leaf("lit", 0.0)

#: How novomodelo reads a data term, which is no LP term: a capacity cannot
#: scale an LP variable.
DATA_TERMS: Mapping[str, str] = {
    "bus_load_value": "data",
    "hydro_availability": "capacity",
}

_OPERATIONS: Mapping[str, str] = {"+": "add", "-": "sub", "*": "mul", "/": "div"}

_PRODUCT = "a product of two LP terms is not linear"
_DIVISION = "a division by an expression that reads an LP term is not linear"
_BY_ZERO = "a division by zero"
_NOT_FINITE = "evaluates to a value that is not finite"

_FOLD: Mapping[str, Callable[[float, float], float]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


@dataclass(frozen=True)
class _Form:
    """A linear form: each LP variable, by its call, with its coefficient
    (``None`` for a unit coefficient not written), and the constant."""

    terms: Mapping[str, _Program | None]
    constant: _Program | None


type _Lowered = _Program | _Form

#: A translated node and the source node it was translated from, ``None``
#: where the translation wrote more than the source.
type _Written = tuple[Node, Node | None]


class _Typing:
    """Types a text as novomodelo types it before it lowers it: whether each
    operand reads an LP variable outside its conditions, a named expression by
    its body, typed once."""

    def __init__(self, where: str, bodies: Callable[[str], Body | None]) -> None:
        self._where = where
        self._bodies = bodies
        self._named: dict[str, bool] = {}

    def linear(self, node: Node, source: Node | None, context: str | None) -> bool:
        """Whether *node* reads an LP variable outside its conditions; refuse
        a product in it that is not linear, and a number that is not finite."""
        match node:
            case Number(text):
                if not math.isfinite(float(text)):
                    written = node if source is None else source
                    raise _malformed(
                        self._where, written, context, "a number that is not finite"
                    )
                return False
            case Param(name):
                return self._named_linear(name)
            case Call("if", (condition, then, otherwise)):
                self.linear(condition, source_child(source, 0), context)
                chosen = self.linear(then, source_child(source, 1), context)
                return (
                    self.linear(otherwise, source_child(source, 2), context) or chosen
                )
            case Call(name):
                return name not in DATA_TERMS
            case Unary(_, operand) | Group(operand):
                return self.linear(operand, source_child(source, 0), context)
            case Binary("*" | "/"):
                return self._product(node, source, context)
            case Binary(_, left, right):
                first = self.linear(left, source_child(source, 0), context)
                return self.linear(right, source_child(source, 1), context) or first
        raise ValueError(f"{self._where}: {render(node)} is not an arithmetic term")

    def _product(self, node: Binary, source: Node | None, context: str | None) -> bool:
        head, steps = _chain(node, source, {"*", "/"})
        linear = self.linear(*head, context)
        for op, operand, written in steps:
            factor = self.linear(*operand, context)
            if factor and (linear or op == "/"):
                problem = _PRODUCT if op == "*" else _DIVISION
                raise _malformed(self._where, written, context, problem)
            linear = linear or factor
        return linear

    def _named_linear(self, name: str) -> bool:
        """Whether the named expression *name* reads an LP variable; a name
        read in a cycle reads none here, and the lowering refuses the cycle."""
        if name not in self._named:
            self._named[name] = False
            body = self._bodies(name)
            if body is not None:
                self._named[name] = self.linear(
                    body.translated, body.source, body.context
                )
        return self._named[name]


class _Lowering:
    def __init__(self, where: str, bodies: Callable[[str], Body | None]) -> None:
        self._where = where
        self._bodies = bodies
        self._inlined: dict[str, _Lowered] = {}
        self._open: list[str] = []
        self._indices = itertools.count()

    def lower(self, node: Node, source: Node | None, context: str | None) -> _Lowered:
        match node:
            case Number(text):
                return _Leaf("lit", float(text))
            case Param(name):
                return self._named(name)
            case Call("if", (condition, then, otherwise)):
                self.condition(condition, source_child(source, 0), context)
                se = node if source is None else source
                return self._conditional(
                    (then, source_child(source, 1)),
                    (otherwise, source_child(source, 2)),
                    se,
                    context,
                )
            case Call(name) if name in DATA_TERMS:
                return _Leaf(DATA_TERMS[name], render(node))
            case Call():
                return _Form({render(node): None}, None)
            case Unary("-", operand):
                return _negate(self.lower(operand, source_child(source, 0), context))
            case Unary(_, operand) | Group(operand):
                return self.lower(operand, source_child(source, 0), context)
            case Binary("+" | "-"):
                return self._sum(node, source, context)
            case Binary("*" | "/"):
                return self._product(node, source, context)
        raise ValueError(f"{self._where}: {render(node)} is not an arithmetic term")

    def condition(self, node: Node, source: Node | None, context: str | None) -> None:
        """Lower both sides of each comparison of the condition *node*, as
        novomodelo lowers a condition, for the operations they fold."""
        match node:
            case Binary("&" | "|", left, right):
                self.condition(left, source_child(source, 0), context)
                self.condition(right, source_child(source, 1), context)
            case Binary(_, left, right):
                self.lower(left, source_child(source, 0), context)
                self.lower(right, source_child(source, 1), context)
            case _:
                raise ValueError(f"{self._where}: {render(node)} is not a condition")

    def _named(self, name: str) -> _Lowered:
        if name in self._inlined:
            return self._inlined[name]
        body = self._bodies(name)
        if body is None:
            return _Leaf("param", name)
        if name in self._open:
            cycle = [*self._open[self._open.index(name) :], name]
            raise MalformedElectricalExpression(
                f"{self._where}: electrical expressions form a cycle: "
                f"{' -> '.join(cycle)}"
            )
        self._open.append(name)
        lowered = self.lower(body.translated, body.source, body.context)
        self._open.pop()
        self._inlined[name] = lowered
        return lowered

    def _sum(self, node: Binary, source: Node | None, context: str | None) -> _Lowered:
        head, steps = _chain(node, source, {"+", "-"})
        total = self.lower(*head, context)
        for op, operand, written in steps:
            value = self.lower(*operand, context)
            with self._folding(written, context):
                if isinstance(total, _Form) or isinstance(value, _Form):
                    total = _combine(_as_form(total), _as_form(value), _OPERATIONS[op])
                else:
                    total = _binary(_OPERATIONS[op], total, value)
        return total

    def _product(
        self, node: Binary, source: Node | None, context: str | None
    ) -> _Lowered:
        head, steps = _chain(node, source, {"*", "/"})
        total = self.lower(*head, context)
        for op, operand, written in steps:
            factor = self.lower(*operand, context)
            with self._folding(written, context):
                if isinstance(factor, _Form):
                    if isinstance(total, _Form) or op == "/":
                        # _Typing refuses this product first; without the raise,
                        # a gap in it would lower a division by an LP term as a
                        # product.
                        raise ValueError(
                            f"{self._where}: {render(written)} is not linear"
                        )
                    self._check_scale(total, written, context)
                    total = _scaled(factor, "mul", total, scale_first=True)
                elif isinstance(total, _Form):
                    self._check_scale(factor, written, context)
                    total = _scaled(total, _OPERATIONS[op], factor, scale_first=False)
                else:
                    total = _binary(_OPERATIONS[op], total, factor)
        return total

    @contextlib.contextmanager
    def _folding(self, written: Node, context: str | None) -> Iterator[None]:
        """Refuse the step *written* of a chain when it folds an operation on
        two numbers novomodelo does not fold."""
        try:
            yield
        except _Refused as refused:
            raise _malformed(self._where, written, context, str(refused)) from None

    def _check_scale(self, scale: _Program, written: Node, context: str | None) -> None:
        """Refuse *scale*, which multiplies or divides an LP variable in the
        product *written*, when it reads a plant's availability or else a
        ``se``."""
        leaves = list(_leaves(scale))
        if any(isinstance(leaf, _Leaf) and leaf.kind == "capacity" for leaf in leaves):
            # TRACKED NOVOMODELO-GAP (C47): novomodelo moves a plant's
            # availability only into the bounds, never into a coefficient.
            # Remove when novomodelo accepts hydro_availability in a condition
            # and as the coefficient of an LP variable.
            raise UnsupportedSourceError(
                f"{self._where}: {render(written)}{_in(context)}: novomodelo does "
                "not accept a plant's availability (hydro_availability) as the "
                "coefficient of an LP term"
            )
        for leaf in leaves:
            if isinstance(leaf, _Selector):
                self._refuse(leaf.se, leaf.context)

    def _conditional(
        self, then: _Written, otherwise: _Written, se: Node, context: str | None
    ) -> _Lowered:
        chosen = self.lower(*then, context)
        other = self.lower(*otherwise, context)
        if not isinstance(chosen, _Form) and not isinstance(other, _Form):
            return self._selector(se, context)
        chosen, other = _as_form(chosen), _as_form(other)
        if not _same_terms(chosen, other):
            self._refuse(se, context)
        if chosen.constant is None and other.constant is None:
            return chosen
        first = _ZERO if chosen.constant is None else chosen.constant
        second = _ZERO if other.constant is None else other.constant
        if first == second:
            return _Form(chosen.terms, first)
        return _Form(chosen.terms, self._selector(se, context))

    def _selector(self, se: Node, context: str | None) -> _Selector:
        return _Selector(next(self._indices), se, context)

    def _refuse(self, se: Node, context: str | None) -> NoReturn:
        # TRACKED NOVOMODELO-GAP (C46): novomodelo selects between the branches
        # of an if() only where they differ in constants and data. Remove when
        # novomodelo accepts branches that give an LP variable different
        # coefficients.
        raise UnsupportedSourceError(
            f"{self._where}: {render(se)}{_in(context)}: the branches of the se write "
            "different LP terms or give an LP term different coefficients; "
            "novomodelo accepts a se whose branches differ only in constants "
            "and data"
        )


def _in(context: str | None) -> str:
    return "" if context is None else f", in {context}"


def _malformed(
    where: str, written: Node, context: str | None, problem: str
) -> MalformedElectricalExpression:
    return MalformedElectricalExpression(
        f"{where}: {render(written)}{_in(context)}: {problem}"
    )


def _scaled(form: _Form, name: str, scale: _Program, *, scale_first: bool) -> _Form:
    """*form* multiplied or divided by *scale*, written before *form* when
    *scale_first*: a unit coefficient becomes *scale* in a product and
    ``1 / scale`` in a division."""

    def apply(value: _Program) -> _Program:
        if scale_first:
            return _binary(name, scale, value)
        return _binary(name, value, scale)

    unit = scale if name == "mul" else apply(_ONE)
    return _Form(
        {
            variable: unit if coefficient is None else apply(coefficient)
            for variable, coefficient in form.terms.items()
        },
        None if form.constant is None else apply(form.constant),
    )


def source_child(source: Node | None, index: int) -> Node | None:
    """The child at *index* of *source*, which the translated node at the same
    place has at that index too; ``None`` where the translation wrote more
    than *source*, as it writes the system load as a sum."""
    match source:
        case Unary(_, operand) | Group(operand):
            children: tuple[Node, ...] = (operand,)
        case Binary(_, left, right):
            children = (left, right)
        case Call(_, args):
            children = args
        case _:
            return None
    return children[index] if index < len(children) else None


def _chain(
    node: Binary, source: Node | None, ops: set[str]
) -> tuple[_Written, list[tuple[str, _Written, Node]]]:
    """The head and the steps of the chain of *ops* that *node* ends, as
    novomodelo reads it: ``a - b + c`` is ``a``, then ``- b`` and ``+ c``.
    A step holds its operator, its operand, and the chain up to it as written
    (``a - b`` for ``- b``)."""
    steps: list[tuple[str, _Written, Node]] = []
    current: Node = node
    while isinstance(current, Binary) and current.op in ops:
        written = current if source is None else source
        steps.append((current.op, (current.right, source_child(source, 1)), written))
        current, source = current.left, source_child(source, 0)
    return (current, source), steps[::-1]


def _binary(name: str, left: _Program, right: _Program) -> _Program:
    if name == "div" and right == _ZERO:
        raise _Refused(_BY_ZERO)
    match left, right:
        case _Leaf("lit", float(a)), _Leaf("lit", float(b)):
            value = _FOLD[name](a, b)
            if not math.isfinite(value):
                raise _Refused(_NOT_FINITE)
            return _Leaf("lit", value)
    return _Operation(name, (left, right))


def _neg(value: _Program) -> _Program:
    match value:
        case _Leaf("lit", float(a)):
            return _Leaf("lit", -a)
    return _Operation("neg", (value,))


def _negate(value: _Lowered) -> _Lowered:
    if not isinstance(value, _Form):
        return _neg(value)
    return _Form(
        {
            variable: _neg(_unit(coefficient))
            for variable, coefficient in value.terms.items()
        },
        None if value.constant is None else _neg(value.constant),
    )


def _unit(coefficient: _Program | None) -> _Program:
    return _ONE if coefficient is None else coefficient


def _as_form(value: _Lowered) -> _Form:
    return value if isinstance(value, _Form) else _Form({}, value)


def _combine(total: _Form, value: _Form, name: str) -> _Form:
    """*value* added to or subtracted from *total*: a variable already in
    *total* has its coefficients combined, and a new one is appended."""
    terms = dict(total.terms)
    for variable, coefficient in value.terms.items():
        if variable in terms:
            terms[variable] = _binary(name, _unit(terms[variable]), _unit(coefficient))
        elif name == "add":
            terms[variable] = coefficient
        else:
            terms[variable] = _neg(_unit(coefficient))
    if value.constant is None:
        constant = total.constant
    elif total.constant is None:
        constant = value.constant if name == "add" else _neg(value.constant)
    else:
        constant = _binary(name, total.constant, value.constant)
    return _Form(terms, constant)


def _same_terms(first: _Form, second: _Form) -> bool:
    return len(first.terms) == len(second.terms) and all(
        variable in second.terms and _unit(second.terms[variable]) == _unit(coefficient)
        for variable, coefficient in first.terms.items()
    )


def _leaves(program: _Program) -> Iterator[_Leaf | _Selector]:
    """The numbers, parameters, terms and selectors *program* reads, from the
    left, a subprogram that recurs read once."""
    pending: list[_Program] = [program]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, _Operation):
            pending.extend(reversed(current.operands))
        else:
            yield current
