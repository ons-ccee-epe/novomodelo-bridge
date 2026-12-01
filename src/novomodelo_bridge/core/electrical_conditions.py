"""Refuse a translated condition that reads more than input data.

A condition, the first argument of a ``se`` and the whole of an activation
rule, reads input data: loads, aliases, data terms, parameters and named
expressions that read no LP term. The source model's manual has a condition
cite input values only, and novomodelo lowers one to a value of data alone.
:func:`check_conditions` refuses an LP term in a condition, or a named
expression that reads one, as malformed, and refuses two texts novomodelo does
not accept: a plant's availability, ``hydro_availability``, read in a
condition, directly, through a named expression or through the branches of a
``se``; and a ``se`` in an activation rule, also one in a named expression
the rule reads.

Of several faults, the one novomodelo finds first is reported. In a formula,
the terms its own conditions cite come first, a named expression counting as an
LP term when it reads one; then, in the order the text cites them, what a
condition reads through a named expression and what each named expression
holds. In an activation rule, each term is found where it is written, a named
expression where it is read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

from novomodelo_bridge.core.electrical_branches import DATA_TERMS, Body, source_child
from novomodelo_bridge.core.electrical_language import (
    Binary,
    Call,
    Group,
    MalformedElectricalExpression,
    Node,
    Param,
    Unary,
    render,
)
from novomodelo_bridge.core.errors import UnsupportedSourceError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_AVAILABILITY = "hydro_availability"

#: A reference a condition reads, as written, and the expression it is written
#: in (``None`` for the text itself).
type _Via = tuple[str, str | None]


def check_conditions(
    translated: Node,
    source: Node,
    where: str,
    bodies: Callable[[str], Body | None],
    *,
    rule: bool = False,
) -> None:
    """Refuse *translated*, the translation of *source*, when a condition in
    it, or in a named expression it inlines, reads more than input data; with
    *rule*, *translated* is an activation rule, all of which is a condition.

    *where* names the text, and every message starts with it. ``bodies(name)``
    gives the named expression ``@name`` inlines, or ``None`` for a
    parameter. A message cites the term as written, and the expression it is
    written in when that is not the text itself; a term a condition reads
    through a named expression is cited after the reference to it.

    Raises
    ------
    MalformedElectricalExpression
        A condition reads an LP term, or a named expression that reads one.
    UnsupportedSourceError
        A condition reads a plant's availability, or an activation rule holds
        a ``se``.
    """
    walk = _Walk(where, bodies, rule=rule)
    if rule:
        walk.lower(translated, source, None, in_condition=True, via=None)
    else:
        walk.text(translated, source, None, via=None)


def _is_lp_term(name: str) -> bool:
    return name not in DATA_TERMS


def _is_availability(name: str) -> bool:
    return name == _AVAILABILITY


class _Walk:
    def __init__(
        self, where: str, bodies: Callable[[str], Body | None], *, rule: bool
    ) -> None:
        self._where = where
        self._bodies = bodies
        self._rule = rule
        self._walked: set[str] = set()
        self._found: dict[tuple[str, Callable[[str], bool]], str | None] = {}

    def text(
        self, node: Node, source: Node | None, context: str | None, *, via: _Via | None
    ) -> None:
        """Check a formula or the body of a named expression: the terms its
        own conditions cite, then all it reads in the order written."""
        self._typed(node, source, context, in_condition=False, via=via)
        self.lower(node, source, context, in_condition=False, via=via)

    def _typed(
        self,
        node: Node,
        source: Node | None,
        context: str | None,
        *,
        in_condition: bool,
        via: _Via | None,
    ) -> None:
        """Check the terms written in the conditions of *node*, a named
        expression only for whether it reads an LP term, as novomodelo types a
        text before it lowers it."""
        if in_condition and isinstance(node, Call | Param) and not _is_if(node):
            self._check_term(node, source, context, via)
            return
        for child, child_source, inside in _operands(node, source, in_condition):
            self._typed(child, child_source, context, in_condition=inside, via=via)

    def lower(
        self,
        node: Node,
        source: Node | None,
        context: str | None,
        *,
        in_condition: bool,
        via: _Via | None,
    ) -> None:
        """Check all *node* reads in the order written, a named expression
        where it is read, as novomodelo lowers a text; in an activation rule,
        refuse an ``if`` once what it reads is checked."""
        if isinstance(node, Param):
            self._read(node, source, context, in_condition=in_condition, via=via)
            return
        if in_condition and isinstance(node, Call) and not _is_if(node):
            self._check_term(node, source, context, via)
            return
        for child, child_source, inside in _operands(node, source, in_condition):
            self.lower(child, child_source, context, in_condition=inside, via=via)
        if self._rule and _is_if(node):
            cited = _cite(_written(node, source), context, via)
            # TRACKED NOVOMODELO-GAP (C48): novomodelo lowers an activation
            # condition to data alone and creates no selector for it. Remove
            # when novomodelo accepts if() in an activation condition.
            raise UnsupportedSourceError(
                f"{self._where}: {cited}: novomodelo does not accept a se in an "
                "activation rule"
            )

    def _read(
        self,
        node: Param,
        source: Node | None,
        context: str | None,
        *,
        in_condition: bool,
        via: _Via | None,
    ) -> None:
        """Check the named expression *node* reads: its body, and in a
        condition what the value it gives reads."""
        body = self._bodies(node.name)
        if body is None:
            return
        if not in_condition:
            self._inline(node.name, body, via)
            return
        self._check_term(node, source, context, via)
        reference = via or (_written(node, source), context)
        self._inline(node.name, body, reference)
        if (availability := self._reads(node.name, _is_availability)) is not None:
            self._refuse_availability(_cite(availability, None, reference))

    def _check_term(
        self,
        node: Call | Param,
        source: Node | None,
        context: str | None,
        via: _Via | None,
    ) -> None:
        """Refuse *node*, read in a condition, when it is a plant's
        availability, an LP term, or a named expression that reads one."""
        written = _written(node, source)
        match node:
            case Call(name) if _is_availability(name):
                self._refuse_availability(_cite(written, context, via))
            case Call(name) if _is_lp_term(name):
                cited = _cite(written, context, via)
            case Param(name) if (term := self._reads(name, _is_lp_term)) is not None:
                cited = _cite(term, None, via or (written, context))
            case _:
                return
        raise MalformedElectricalExpression(
            f"{self._where}: {cited}: a condition reads input data only, not a "
            "decision variable"
        )

    def _refuse_availability(self, cited: str) -> NoReturn:
        # TRACKED NOVOMODELO-GAP (C47): novomodelo resolves a plant's
        # availability per stage and block, not per scenario, so a condition
        # cannot read it. Remove when novomodelo accepts hydro_availability in
        # a condition and as the coefficient of an LP variable.
        raise UnsupportedSourceError(
            f"{self._where}: {cited}: novomodelo does not accept a plant's "
            "availability (hydro_availability) in a condition"
        )

    def _inline(self, name: str, body: Body, via: _Via | None) -> None:
        if name not in self._walked:
            self._walked.add(name)
            self.text(body.translated, body.source, body.context, via=via)

    def _reads(self, name: str, wanted: Callable[[str], bool]) -> str | None:
        """The first term *wanted* takes that the value of the named expression
        *name* reads, as written; a name read in a cycle reads nothing more."""
        key = (name, wanted)
        if key not in self._found:
            self._found[key] = None
            body = self._bodies(name)
            if body is not None:
                self._found[key] = self._first(body.translated, body.source, wanted)
        return self._found[key]

    def _first(
        self, node: Node, source: Node | None, wanted: Callable[[str], bool]
    ) -> str | None:
        """The first term *wanted* takes that *node* reads outside its
        conditions, as written, through the named expressions it reads."""
        match node:
            case Param(name):
                return self._reads(name, wanted)
            case Call(name) if not _is_if(node):
                return _written(node, source) if wanted(name) else None
        for child, child_source, inside in _operands(node, source, in_condition=False):
            if inside:
                continue
            if (term := self._first(child, child_source, wanted)) is not None:
                return term
        return None


def _operands(
    node: Node, source: Node | None, in_condition: bool
) -> Iterator[tuple[Node, Node | None, bool]]:
    """The operands of *node* in the order written, each with its source and
    whether it is in a condition, as the condition of an ``if`` is; a term
    has none."""
    match node:
        case Call("if", args):
            for index, arg in enumerate(args):
                yield arg, source_child(source, index), in_condition or index == 0
        case Unary(_, operand) | Group(operand):
            yield operand, source_child(source, 0), in_condition
        case Binary(_, left, right):
            yield left, source_child(source, 0), in_condition
            yield right, source_child(source, 1), in_condition


def _is_if(node: Node) -> bool:
    return isinstance(node, Call) and node.name == "if"


def _written(node: Node, source: Node | None) -> str:
    return render(node if source is None else source)


def _cite(term: str, context: str | None, via: _Via | None) -> str:
    if via is None:
        return term if context is None else f"{term}, in {context}"
    reference, at = via
    return f"{_cite(reference, at, None)}, which reads {term}"
