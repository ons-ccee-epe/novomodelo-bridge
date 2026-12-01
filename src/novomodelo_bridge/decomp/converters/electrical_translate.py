"""The DECOMP side of the translation of the LIBS electrical texts: the entity
tables a translated call cites (:func:`entity_tables`), the name novomodelo
reads each name of the model by (:class:`NameTable`), and the scope the
shared :class:`~novomodelo_bridge.core.electrical_translate.Translator` reads
the model in (:class:`LibsScope`), and whether a declared expression is of
data alone (:func:`is_parameter_expression`), which novomodelo reads as one
parameter.

Every name a text cites, other than a load, is read as ``@name``: a declared
expression or alias, a data term, and the formula of the restriction an
``re(R)`` cites, which is an expression of its own.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from novomodelo_bridge.core.diagnostics import (
    Diagnostic,
    DiagnosticTable,
    Severity,
    emit,
)
from novomodelo_bridge.core.electrical_language import (
    Binary,
    Call,
    Group,
    MalformedElectricalExpression,
    Name,
    NameKind,
    Node,
    Number,
    Param,
    Unary,
    classify_name,
    is_data_term,
    iter_nodes,
    parse_condition,
    parse_expression,
)
from novomodelo_bridge.core.electrical_translate import (
    CodeMap,
    EntityTables,
    MachineSets,
    NamedText,
    parse_in_context,
    reference_code,
    restriction_formula_name,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterator,
        Mapping,
        Sequence,
        Set,
    )

    from novomodelo_bridge.decomp.converters.contracts import Contract
    from novomodelo_bridge.decomp.converters.libs_electrical import (
        LibsElectricalModel,
    )

_LOG = logging.getLogger(__name__)


def entity_tables(
    code_map: CodeMap,
    machine_sets: MachineSets,
    contracts: Sequence[Contract],
    *,
    line_map: Mapping[tuple[int, int], int],
    idle_hydros: Collection[int],
) -> EntityTables:
    """Bundle the id tables with the declared kind of each of ``contracts``,
    the bus pair of each line of ``line_map`` (keyed by its declared bus
    pair, as ``build_fi_line_map`` gives it), the plants DECOMP does not
    operate, ``idle_hydros``, and the numbers of ``contracts`` the
    ``contracts`` table of ``code_map`` leaves out, which more than one
    contract declares."""
    numbers = code_map.get("contracts", {})
    return EntityTables(
        code_map,
        machine_sets,
        {contract.id: contract.kind for contract in contracts},
        lines=frozenset((min(pair), max(pair)) for pair in line_map),
        idle={"hydros": frozenset(idle_hydros)},
        ambiguous={
            "contracts": frozenset(
                contract.numero
                for contract in contracts
                if contract.numero not in numbers
            )
        },
    )


@dataclass(frozen=True)
class NameTable:
    """The name novomodelo reads each name of the model by, as ``@name``
    (:func:`build_name_table`).

    Each lookup by a name or a code of the model raises ``KeyError`` for one
    the table does not hold.
    """

    _expressions: Mapping[str, str]
    _aliases: Mapping[str, str]
    _data: Mapping[str, str]
    _references: Mapping[int, str]

    def expression(self, name: str) -> str:
        """The name of the declared expression *name*."""
        return self._expressions[name]

    def alias(self, name: str) -> str:
        """The name of the declared alias *name*, unless an expression shadows it."""
        return self._aliases[name]

    def data(self, name: str) -> str:
        """The name of the parameter of the cited data term *name*, unless a
        declaration shadows it."""
        return self._data[name]

    def reference(self, code: int) -> str:
        """The name of the expression an ``re(code)`` reads: the formula of
        restriction *code*."""
        return self._references[code]

    def declaration(self, emitted: str) -> str | int | None:
        """The declared expression, by its deck name, or the code of the
        restriction whose formula the table names *emitted*; ``None`` for any
        other name."""
        return self._declarations.get(emitted)

    @functools.cached_property
    def _declarations(self) -> Mapping[str, str | int]:
        return {emitted: name for name, emitted in self._expressions.items()} | {
            emitted: code for code, emitted in self._references.items()
        }


def build_name_table(
    model: LibsElectricalModel, *, reserved: frozenset[str]
) -> NameTable:
    """Name the model's expressions and aliases, the data terms its texts cite
    and the restriction formula each ``re(R)`` reads.

    A deck name passes verbatim unless it is not a novomodelo identifier or it
    collides with ``reserved`` (the names other conversions declare as
    parameters) or with a generated ``restriction_<R>_formula``. The names that
    pass are taken first; then each other name, in the order expressions,
    aliases, data terms, each by name, has its invalid characters replaced by
    ``_`` and takes the smallest free ``_<n>`` suffix from 2. A shadowed name
    (an alias by an expression, a data term by either) is not in the table.
    Neither the table nor the warnings depend on the insertion order of the
    model's mappings.

    Raises
    ------
    MalformedElectricalExpression
        A text of the model does not parse.
    ValueError
        A generated name is reserved.
    """
    data_terms: set[str] = set()
    codes: set[int] = set()
    for node in (node for tree in _model_trees(model) for node in iter_nodes(tree)):
        match node:
            case Name(name) | Call(name, ()) if is_data_term(name):
                data_terms.add(name)
            case Call("re") if (code := reference_code(node)) is not None:
                codes.add(code)
    references = {code: restriction_formula_name(code) for code in sorted(codes)}
    if reserved_references := sorted(reserved.intersection(references.values())):
        raise ValueError(
            f"the generated expression names {reserved_references} are already "
            "declared as parameters by another conversion"
        )
    declared_as = {name: "alias" for name in model.aliases} | {
        name: "expression" for name in model.expressions
    }
    _warn_shadowed(
        sorted(model.aliases.keys() & model.expressions.keys()),
        [[name, declared_as[name]] for name in sorted(data_terms & declared_as.keys())],
    )
    emitted = _assign(
        {
            "expression": sorted(model.expressions),
            "alias": sorted(model.aliases.keys() - model.expressions.keys()),
            "data term": sorted(data_terms - declared_as.keys()),
        },
        reserved.union(references.values()),
    )
    return NameTable(
        emitted["expression"], emitted["alias"], emitted["data term"], references
    )


@dataclass(frozen=True)
class LibsScope:
    """The :class:`~novomodelo_bridge.core.electrical_translate.TranslationScope`
    of ``model``: every name it resolves reads as ``@name`` under the name
    ``names`` gives it, ``names`` being :func:`build_name_table` of the same
    ``model``."""

    model: LibsElectricalModel
    names: NameTable

    def is_expression(self, name: str) -> bool:
        return self.model.is_expression(name)

    def is_alias(self, name: str) -> bool:
        return self.model.is_alias(name)

    def expression(self, name: str) -> Node:
        return Param(self.names.expression(name))

    def alias(self, name: str) -> Node:
        return Param(self.names.alias(name))

    def data(self, name: str) -> Node:
        return Param(self.names.data(name))

    def reference(self, code: int, where: str) -> Node:
        """``@restriction_<code>_formula``.

        Raises
        ------
        MalformedElectricalExpression
            The model does not declare restriction *code*, or declares it only
            by per-period rows.
        """
        if code not in self.model.restrictions:
            problem = f"restriction {code} is not declared"
        elif self.model.restrictions[code].lhs is None:
            problem = (
                f"restriction {code} has no formula of its own; it is declared "
                "only by per-period rows"
            )
        else:
            return Param(self.names.reference(code))
        raise MalformedElectricalExpression(f"{where}: {problem}")

    def body(self, name: str) -> NamedText | None:
        """The formula of the expression or of the restriction ``@name``
        names, unless it is an expression of data alone."""
        match self.names.declaration(name):
            case int(code) if (lhs := self.model.restrictions[code].lhs) is not None:
                return NamedText(lhs, f"restriction {code} formula")
            case str(expression) if not is_parameter_expression(expression, self.model):
                return NamedText(
                    self.model.expressions[expression].formula,
                    f"expression {expression}",
                )
        return None


def is_parameter_expression(name: str, model: LibsElectricalModel) -> bool:
    """Whether the declared expression *name* is arithmetic over data only.

    It is when its text holds only numbers, signs, parentheses, ``+ - * /``
    and names (or ``carga_ande()`` and ``peq_…()`` without arguments) of
    aliases, data terms and expressions that are data-only themselves. Any
    other call or a load name keeps it an expression of the electrical file.

    Raises
    ------
    MalformedElectricalExpression
        The expressions *name* cites, directly or through others, form a
        cycle (the message lists it from *name*'s side), or a body does not
        parse.
    """
    verdicts: dict[str, bool] = {}
    path: list[str] = []

    def classify(expression: str) -> bool:
        if expression in path:
            cycle = [*path[path.index(expression) :], expression]
            raise MalformedElectricalExpression(
                f"electrical expressions form a cycle: {' -> '.join(cycle)}"
            )
        if expression not in verdicts:
            path.append(expression)
            tree = parse_expression(model.expressions[expression].formula)
            # Every node, not up to the first non-data one: a cycle fails the
            # same way whatever operand comes first.
            verdicts[expression] = all(
                [_is_data_node(node, model, classify) for node in iter_nodes(tree)]
            )
            path.pop()
        return verdicts[expression]

    return classify(name)


def _is_data_node(
    node: Node, model: LibsElectricalModel, is_parameter: Callable[[str], bool]
) -> bool:
    """Whether *node* itself, not its children, keeps its expression data-only."""
    match node:
        # Only + - * / outside a se() condition, and the se call is not data.
        case Number() | Unary() | Group() | Binary():
            return True
        case Name(name):
            match classify_name(name, model):
                case NameKind.EXPRESSION:
                    return is_parameter(name)
                case NameKind.ALIAS | NameKind.DATA | NameKind.SMALL_PLANT:
                    return True
                case NameKind.LOAD | NameKind.UNRECOGNIZED:
                    return False
        case Call(name, ()) if is_data_term(name):
            return _is_data_node(Name(name), model, is_parameter)
    return False


def _model_trees(model: LibsElectricalModel) -> Iterator[Node]:
    for name, expression in model.expressions.items():
        yield parse_in_context(
            parse_expression, expression.formula, f"expression {name}"
        )
    for code, restriction in model.restrictions.items():
        texts = (
            restriction.lhs,
            restriction.rhs,
            *(side for row in restriction.overrides for side in (row.lhs, row.rhs)),
            *(row.formula for row in restriction.formula_overrides),
        )
        for text in texts:
            if text is not None:
                yield parse_in_context(parse_expression, text, f"restriction {code}")
    for code, condition in model.rules.items():
        yield parse_in_context(parse_condition, condition, f"activation rule {code}")


def _is_identifier(name: str) -> bool:
    return (name[:1].isalpha() or name.startswith("_")) and all(
        char.isalnum() or char == "_" for char in name
    )


def _sanitize(name: str, taken: Set[str]) -> str:
    base = "".join(char if char.isalnum() or char == "_" else "_" for char in name)
    if not _is_identifier(base):
        base = f"_{base}"
    candidate, suffix = base, 2
    while candidate in taken:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    return candidate


def _assign(
    groups: Mapping[str, Sequence[str]], fixed: Set[str]
) -> dict[str, dict[str, str]]:
    kept = {
        name
        for names in groups.values()
        for name in names
        if _is_identifier(name) and name not in fixed
    }
    taken = set(fixed) | kept
    emitted: dict[str, dict[str, str]] = {kind: {} for kind in groups}
    changes: list[list[str]] = []
    for kind, names in groups.items():
        for name in names:
            if name in kept:
                emitted[kind][name] = name
                continue
            emitted[kind][name] = sanitized = _sanitize(name, taken)
            taken.add(sanitized)
            reason = (
                f"collides with {name}"
                if _is_identifier(name)
                else "invalid identifier"
            )
            changes.append([name, kind, sanitized, reason])
    if changes:
        emit(
            Diagnostic(
                code="decomp-electrical-name-sanitized",
                severity=Severity.INFO,
                category="Special constraints",
                title=(
                    f"Electrical constraint names changed to fit novomodelo "
                    f"({len(changes)})"
                ),
                summary=(
                    "The listed names of the LIBS electrical file are not "
                    "novomodelo identifiers or collide with a name the "
                    "conversion declares. The case writes each under the name "
                    "in the table, and every formula reads it under that name, "
                    "so the results do not change."
                ),
                table=DiagnosticTable(
                    columns=["Name", "Kind", "Emitted as", "Reason"], rows=changes
                ),
                remediation=(
                    "Rename them in the deck to keep the deck's names in the "
                    "converted case."
                ),
            ),
            logger=_LOG,
        )
    return emitted


def _warn_shadowed(aliases: Sequence[str], data_terms: Sequence[list[str]]) -> None:
    if aliases:
        emit(
            Diagnostic(
                code="decomp-electrical-alias-shadowed",
                severity=Severity.INFO,
                category="Special constraints",
                title=f"Aliases hidden by an expression of the same name ({len(aliases)})",
                summary=(
                    "The LIBS electrical file declares each listed name both as "
                    "an expression and as an alias. Formulas that cite the name "
                    "read the expression, as in DECOMP, and the conversion "
                    "leaves the alias out."
                ),
                table=DiagnosticTable(
                    columns=["Name"], rows=[[name] for name in aliases]
                ),
                remediation="Rename the alias or the expression to read both.",
            ),
            logger=_LOG,
        )
    if data_terms:
        emit(
            Diagnostic(
                code="decomp-electrical-data-alias-shadowed",
                severity=Severity.INFO,
                category="Special constraints",
                title=(
                    "Data parameters left out because the deck declares the name "
                    f"({len(data_terms)})"
                ),
                summary=(
                    "The LIBS electrical file declares each listed name, which "
                    "the conversion would otherwise create as a parameter from "
                    "the ANDE load (RI) or a PQ series. Formulas that cite the "
                    "name read the declared definition, as in DECOMP, and no "
                    "parameter is created from the register values."
                ),
                table=DiagnosticTable(columns=["Name", "Declared as"], rows=data_terms),
                remediation=(
                    "Rename or remove the declaration to read the RI or PQ "
                    "values instead."
                ),
            ),
            logger=_LOG,
        )
